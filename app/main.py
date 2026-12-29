import asyncio
import os
import re
from datetime import datetime, timezone
from dotenv import load_dotenv

from app.conversation.context_manager import CompactionConfig, ContextManager
from app.conversation.manager import ConversationManager
from app.llm.factory import get_provider
from app.llm.openai_compat import OpenAICompatProvider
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

    print(
        f"Chat started (model={model}, store={store_backend}, session={session_id}, "
        f"restored_turns={restored_count}, "
        f"window={ctx.compaction.effective_context_window}). "
        "Commands: /exit, /clear, /stats, /sessions, /new [id], /switch <id>\n"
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
                    f"summary_chars={len(ctx.summary)}\n"
                )
                continue
            if user_input == "/sessions":
                sessions = store.list_sessions()
                if not sessions:
                    print("No saved sessions found.\n")
                    continue
                print("Saved sessions:")
                for item in sessions:
                    marker = "*" if item.session_id == session_id else " "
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
    finally:
        if hasattr(store, "close"):
            store.close()
        if summary_provider is not provider and hasattr(summary_provider, "close"):
            await summary_provider.close()
        if hasattr(provider, "close"):
            await provider.close()


if __name__ == "__main__":
    asyncio.run(chat_loop())
