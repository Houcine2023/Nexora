import dotenv
import os
from openai import OpenAI
import tiktoken
import time
from transformers import AutoTokenizer

dotenv.load_dotenv()


class ChatBot:
    def __init__(self):
        self.hf_token = os.getenv('HF_TOKEN')
        self.llm = OpenAI(
            api_key=os.getenv('GROQ_API_KEY'),
            base_url='https://api.groq.com/openai/v1'
        )

        self.messages = [{
            'role': 'system',
            'content': '''You are a helpful assistant, You are hoss_bot.
             Introduce Yourself as hoss_bot and answer the questions in a friendly manner.'''
        }]

        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.iteration = 0

    def summarize_messages(self):
        if self.iteration % 5 != 0:
            return

        system_messages = [
            m for m in self.messages if m['role'] == 'system'
        ]

        other_messages = [
            m for m in self.messages if m['role'] != 'system'
        ]

        # Preserve the most recent five messages
        early_messages = other_messages[:-5]
        last_messages = other_messages[-5:]

        # Nothing to summarize yet
        if not early_messages:
            return

        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages=[
                {
                    'role': 'system',
                    'content': (
                        'Summarize the conversation concisely, '
                        'keeping key facts, decisions, and context '
                        'necessary for future responses.'
                    )
                },
                *early_messages
            ]
        )

        summarized_message = {
            'role': 'system',
            'content': (
                'Conversation summary:\n'
                f'{response.choices[0].message.content}'
            )
        }

        self.messages = [
            *system_messages,
            summarized_message,
            *last_messages
        ]

    def bot(self, message):

        self.messages.append({
            'role': 'user',
                    'content': message
        })
        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages=self.messages,
            stream=True
        )

        response_text = ''
        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    print(delta, end='', flush=True)
                    response_text += delta
                    time.sleep(0.05)
            if chunk.usage:
                self.total_tokens += chunk.usage.total_tokens
                self.input_tokens += chunk.usage.prompt_tokens
                self.output_tokens += chunk.usage.completion_tokens
        print()
        # answer = response.choices[0].message.content
        self.messages.append({
            'role': 'assistant',
                    'content': response_text
        })

        # self.total_tokens += response.usage.total_tokens
        # self.input_tokens += response.usage.prompt_tokens
        # self.output_tokens += response.usage.completion_tokens
        self.summarize_messages()
        return response_text

    def chat(self):
        # encoding = tiktoken.get_encoding('cl100k_base')
        encoding = AutoTokenizer.from_pretrained(
            'meta-llama/Llama-3.1-8B',
            token=self.hf_token
        )
        while True:
            self.iteration += 1
            user_input = input(
                'Ask Something: (tap q to quit): ').strip().lower()
            if user_input == 'q':
                print('Exiting...')
                break
            token_count = len(encoding.encode(user_input))
            print(token_count)
            if token_count > 10:
                print("you have exceeded the limit...")
                continue
            self.bot(user_input)

    def repport(self):
        for message in self.messages:
            print(message)
        print(f'Total Tokens Used : {self.total_tokens}')
        print(f'${(self.input_tokens * 0.05 + self.output_tokens * 0.08)/1_000_000}')


def main():
    bot = ChatBot()
    bot.chat()
    bot.repport()


if __name__ == '__main__':
    main()
