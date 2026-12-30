import asyncio
import os
import re
from datetime import datetime, timezone
from dotenv import load_dotenv

from app.conversation.context_manager import CompactionConfig, ContextManager
from app.conversation.manager import ConversationManager
from app.llm.factory import get_provider
from app.llm.openai_compat import OpenAICompatProvider
from app.memory.json_store import JsonMemoryStore
from app.memory.manager import MemoryConfig, MemoryManager
from app.memory.postgres_store import PostgresMemoryStore
from app.storage.base import SessionTelemetry
from app.storage.json_store import JsonChatStore
from app.storage.postgres_store import PostgresChatStore

load_dotenv()

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def build_summary_provider(fallback_provider):
    summary_vendor = os.getenv("LLM_SUMMARY_VENDOR", "groq").strip().lower()
    if summary_vendor == "groq":
        groq_key = os.getenv("GROQ_API_KEY")
        if groq_key:
            return OpenAICompatProvider(api_key=groq_key, base_url=GROQ_BASE_URL)
    return fallback_provider


def parse_optional_int(env_name: str) -> int | None:
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def parse_bool_env(env_name: str, default: bool = True) -> bool:
    raw = os.getenv(env_name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def build_store():
    backend = os.getenv("CHAT_STORE_BACKEND", "json").strip().lower()
    if backend == "postgres":
        dsn = os.getenv("DATABASE_URL", "").strip()
        if not dsn:
            raise RuntimeError(
                "DATABASE_URL is required when CHAT_STORE_BACKEND=postgres"
            )
        return PostgresChatStore(dsn=dsn), "postgres"
    return JsonChatStore(), "json"


def build_memory_manager(store_backend: str) -> tuple[MemoryManager, object]:
    global_namespace = os.getenv(
        "MEMORY_NAMESPACE", "global").strip() or "global"
    project_raw = os.getenv("MEMORY_PROJECT_NAMESPACE", "").strip()
    project_namespace = project_raw or None

    auto_extract = parse_bool_env("MEMORY_AUTO_EXTRACT", default=True)
    max_pinned = parse_optional_int("MEMORY_MAX_PINNED") or 8
    max_contextual = parse_optional_int("MEMORY_MAX_CONTEXTUAL") or 6
    max_prompt_chars = parse_optional_int("MEMORY_MAX_PROMPT_CHARS") or 1600

    if store_backend == "postgres":
        dsn = os.getenv("DATABASE_URL", "").strip()
        memory_store = PostgresMemoryStore(dsn=dsn)
    else:
        memory_store = JsonMemoryStore()

    manager = MemoryManager(
        store=memory_store,
        config=MemoryConfig(
            global_namespace=global_namespace,
            project_namespace=project_namespace,
            max_pinned=max_pinned,
            max_contextual=max_contextual,
            max_prompt_chars=max_prompt_chars,
            auto_extract=auto_extract,
        ),
    )
    return manager, memory_store


def normalize_session_id(raw_id: str) -> str | None:
    cleaned = raw_id.strip()
    if not SESSION_ID_PATTERN.fullmatch(cleaned):
        return None
    return cleaned


def generate_session_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"session-{stamp}"


async def chat_loop() -> None:
    provider = get_provider()
    model = os.getenv("LLM_MODEL", "openrouter/free")

    summary_model = os.getenv("LLM_SUMMARY_MODEL", "openai/gpt-oss-20b")
    summary_provider = build_summary_provider(provider)

    vendor = os.getenv("LLM_VENDOR", "openrouter").strip().lower()
    session_id = os.getenv("CHAT_SESSION_ID", "default")
    store, store_backend = build_store()
    memory, memory_store = build_memory_manager(store_backend)
    memory_enabled = True

    override_window = parse_optional_int("LLM_CONTEXT_WINDOW")
    compaction_cfg = CompactionConfig.for_model(
        model,
        summary_model=summary_model,
        override_window=override_window,
    )

    conv = ConversationManager()
    ctx = ContextManager(
        system_prompt="You are a concise, helpful engineering assistant.",
        compaction=compaction_cfg,
    )

    def hydrate_session(target_session_id: str) -> int:
        nonlocal session_id
        session_id = target_session_id

        conv.clear()
        ctx.reset()

        persisted_turns = store.load_turns(session_id)
        if persisted_turns:
            conv.load_turns(persisted_turns)

        summary, compacted_turns, compaction_count = store.load_compaction(
            session_id
        )
        ctx.summary = summary
        ctx.compacted_turns = compacted_turns
        ctx.compaction_count = compaction_count
        return len(persisted_turns)

    def save_telemetry(estimated_tokens: int) -> None:
        store.save_telemetry(
            SessionTelemetry(
                session_id=session_id,
                vendor=vendor,
                model=model,
                summary_model=summary_model,
                estimated_tokens=estimated_tokens,
                total_turns=len(conv.turns()),
                compacted_turns=ctx.compacted_turns,
                compaction_count=ctx.compaction_count,
                has_summary=bool(ctx.summary),
                summary_chars=len(ctx.summary),
            )
        )

    restored_count = hydrate_session(session_id)
    proj_label = memory.config.project_namespace or "none"

    print(
        f"Chat started (model={model}, store={store_backend}, session={session_id}, "
        f"mem_global={memory.config.global_namespace}, mem_project={proj_label}, "
        f"restored_turns={restored_count}, window={ctx.compaction.effective_context_window}). "
        "Commands: /exit, /clear, /stats, /sessions, /new [id], /switch <id>, "
        "/remember <fact>, /remember-project <fact>, /memories [global|project], "
        "/forget <id>, /memory <on|off>\n"
    )

    try:
        while True:
            user_input = (await asyncio.to_thread(input, "You: ")).strip()
            if not user_input:
                continue
            if user_input == "/exit":
                break
            if user_input == "/clear":
                conv.clear()
                ctx.reset()
                store.clear_session(session_id)
                print("History cleared.\n")
                continue
            if user_input == "/stats":
                est = ctx.estimate_tokens(conv.turns(), model=model)
                print(
                    f"[stats] session={session_id} | turns={len(conv.turns())} | "
                    f"est_tokens={est} | window={ctx.compaction.effective_context_window} | "
                    f"trigger={ctx.compaction.trigger_tokens} | "
                    f"compacted_turns={ctx.compacted_turns} | "
                    f"compactions={ctx.compaction_count} | "
                    f"summary_chars={len(ctx.summary)} | memory_enabled={memory_enabled}\n"
                )
                continue
            if user_input == "/sessions":
                sessions = store.list_sessions()
                if not sessions:
                    print("No saved sessions found.\n")
                    continue
                print("Saved sessions:")
                for item in sessions:
                    marker = "->" if item.session_id == session_id else "  "
                    print(
                        f" {marker} {item.session_id} | turns={item.total_turns} | "
                        f"compactions={item.compaction_count} | model={item.model or '-'} | "
                        f"updated={item.updated_at}"
                    )
                print()
                continue
            if user_input == "/new" or user_input.startswith("/new "):
                parts = user_input.split(maxsplit=1)
                requested_id = parts[1] if len(
                    parts) == 2 else generate_session_id()
                new_id = normalize_session_id(requested_id)
                if not new_id:
                    print(
                        "Invalid session ID. Use 1-64 chars: letters, numbers, '-', '_'.\n"
                    )
                    continue
                restored_count = hydrate_session(new_id)
                save_telemetry(0)
                print(
                    f"Switched to new session '{session_id}' "
                    f"(restored_turns={restored_count}).\n"
                )
                continue
            if user_input.startswith("/switch"):
                parts = user_input.split(maxsplit=1)
                if len(parts) < 2 or not parts[1].strip():
                    print("Usage: /switch <session_id>\n")
                    continue
                target_id = normalize_session_id(parts[1])
                if not target_id:
                    print(
                        "Invalid session ID. Use 1-64 chars: letters, numbers, '-', '_'.\n"
                    )
                    continue
                restored_count = hydrate_session(target_id)
                print(
                    f"Switched to session '{session_id}' "
                    f"(restored_turns={restored_count}).\n"
                )
                continue
            if user_input.startswith("/remember-project"):
                parts = user_input.split(maxsplit=1)
                if len(parts) < 2 or not parts[1].strip():
                    print("Usage: /remember-project <fact>\n")
                    continue
                if not memory.config.project_namespace:
                    print(
                        "No MEMORY_PROJECT_NAMESPACE configured; saving to global scope.\n"
                    )
                    rec = memory.remember(parts[1].strip(), scope="global")
                else:
                    rec = memory.remember(parts[1].strip(), scope="project")
                print(
                    f"Saved memory [{rec.id}] ({rec.namespace} | {rec.category}): {rec.content}\n"
                )
                continue
            if user_input.startswith("/remember"):
                parts = user_input.split(maxsplit=1)
                if len(parts) < 2 or not parts[1].strip():
                    print("Usage: /remember <fact>\n")
                    continue
                rec = memory.remember(parts[1].strip(), scope="global")
                print(
                    f"Saved memory [{rec.id}] ({rec.namespace} | {rec.category}): {rec.content}\n"
                )
                continue
            if user_input == "/memories" or user_input.startswith("/memories "):
                parts = user_input.split(maxsplit=1)
                scope_arg = parts[1].strip().lower() if len(
                    parts) == 2 else None
                if scope_arg not in {None, "global", "project"}:
                    print("Usage: /memories [global|project]\n")
                    continue
                records = memory.list_memories(scope=scope_arg)
                label = scope_arg or "global+project"
                if not records:
                    print(f"No memories in scope '{label}'.\n")
                    continue
                print(f"Memories ({label}):")
                for rec in records:
                    print(
                        f"  {rec.id} | {rec.namespace} | [{rec.category}] {rec.content}")
                print()
                continue
            if user_input.startswith("/forget"):
                parts = user_input.split(maxsplit=1)
                if len(parts) < 2 or not parts[1].strip():
                    print("Usage: /forget <memory_id>\n")
                    continue
                mem_id = parts[1].strip()
                deleted = memory.forget(mem_id)
                if deleted:
                    print(f"Forgot memory '{mem_id}'.\n")
                else:
                    print(f"Memory '{mem_id}' not found.\n")
                continue
            if user_input.startswith("/memory"):
                parts = user_input.split(maxsplit=1)
                mode = parts[1].strip().lower() if len(parts) == 2 else ""
                if mode == "on":
                    memory_enabled = True
                    print("Memory injection & extraction: ON\n")
                elif mode == "off":
                    memory_enabled = False
                    print("Memory injection & extraction: OFF (temporary mode)\n")
                else:
                    print(
                        f"Usage: /memory <on|off> (current: {'on' if memory_enabled else 'off'})\n")
                continue
            if user_input.startswith("/"):
                print(
                    f"Unknown command '{user_input}'. Type /memories, /sessions, /stats, "
                    "/switch <id>, /new [id], /remember <fact>, /remember-project <fact>, "
                    "/forget <id>, /memory <on|off>, /clear, or /exit.\n"
                )
                continue

            conv.add_user(user_input)
            store.append_turn(session_id, "user", user_input)

            compacted = await ctx.maybe_compact(
                conv.turns(),
                provider,
                model=model,
                summary_provider=summary_provider,
            )
            if compacted:
                store.save_compaction(
                    session_id,
                    ctx.summary,
                    ctx.compacted_turns,
                    ctx.compaction_count,
                )

            messages = ctx.build_messages(conv.turns())
            if memory_enabled:
                memory_block = memory.build_prompt_block(user_input)
                if memory_block:
                    messages = [
                        {"role": "system", "content": memory_block},
                        *messages,
                    ]

            print("Bot: ", end="", flush=True)
            chunks: list[str] = []
            try:
                async for token in provider.stream(messages, model=model):
                    print(token, end="", flush=True)
                    chunks.append(token)
            except Exception as exc:
                print(f"\n[Stream error: {exc}]\n")
                continue
            print("\n")

            assistant_reply = "".join(chunks)
            if assistant_reply:
                conv.add_assistant(assistant_reply)
                store.append_turn(session_id, "assistant", assistant_reply)
                save_telemetry(ctx.estimate_tokens(conv.turns(), model=model))
                if memory_enabled:
                    changes = await memory.extract_from_turn(
                        user_input,
                        assistant_reply,
                        summary_provider,
                        summary_model,
                    )
                    if changes and parse_bool_env("MEMORY_DEBUG_OPS", default=False):
                        print(f"[memory ops] {', '.join(changes)}\n")
    finally:
        if hasattr(memory_store, "close"):
            memory_store.close()
        if hasattr(store, "close"):
            store.close()
        if summary_provider is not provider and hasattr(summary_provider, "close"):
            await summary_provider.close()
        if hasattr(provider, "close"):
            await provider.close()


if __name__ == "__main__":
    asyncio.run(chat_loop())
