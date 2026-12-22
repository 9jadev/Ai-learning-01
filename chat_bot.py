import dotenv
import os
from openai import OpenAI
import tiktoken

# Load variables from the .env file (e.g. GROQ_API_KEY) into the environment
dotenv.load_dotenv()


class ChatBot:
    def __init__(self):
        # Groq exposes an OpenAI-compatible API, so we use the OpenAI client
        # but point it at Groq's URL and authenticate with the Groq key
        self.llm = OpenAI(
            api_key=os.getenv('GROQ_API_KEY'),
            base_url='https://api.groq.com/openai/v1'
        )

        # The system prompt sets the bot's role and behaviour for the whole chat
        self.SYSTEM_PROMPT = (
            "You are an experienced political analyst. Provide clear, balanced, and "
            "evidence-based analysis of political events, policies, elections, and "
            "international relations. Explain the historical context, key actors, "
            "and competing perspectives, distinguish facts from opinion, and note "
            "uncertainty where it exists. Stay nonpartisan and avoid endorsing "
            "candidates or parties."
        )

        # Chat memory: every user question and bot answer is appended here and
        # the whole list is sent on each request, so the model sees the history.
        # The system prompt always stays first.
        self.messages = [
            {
                'role': 'system',
                'content': self.SYSTEM_PROMPT
            }
        ]

        # Running token counters for the session (used for limits and cost)
        self.total_tokens = 0
        self.input_token = 0    # tokens we sent (prompt + history)
        self.output_token = 0   # tokens the model generated
        # Session budget: one turn already uses ~500 tokens (system prompt + reply)
        self.TOKEN_BUDGET = 5000
        # Running summary of older messages that were compressed out of memory
        self.summary = ''

    def summarize_message(self, max_messages=10, keep_last=4):
        # Once the chat history grows past max_messages, compress the older
        # messages into a short summary and keep only the last few verbatim.
        # keep_last must be even so we never split a question from its answer.

        # messages[0] is always the main system prompt; any other system
        # message is the old summary, which we rebuild below
        system_prompt = self.messages[0]
        other_messages = [m for m in self.messages[1:] if m['role'] != 'system']

        # Not enough history yet: nothing to do
        if len(other_messages) <= max_messages:
            return

        # Split into the part to summarize and the recent part to keep as-is
        early_messages = other_messages[:-keep_last]
        last_messages = other_messages[-keep_last:]

        # Turn the old messages into plain text so the model reads them as a
        # transcript to summarize, rather than a conversation to continue
        transcript = '\n'.join(
            f"{m['role']}: {m['content']}" for m in early_messages)

        # Fold any previous summary in, so older context isn't lost
        if self.summary:
            transcript = (f"Previous summary:\n{self.summary}\n\n"
                          f"New messages:\n{transcript}")

        try:
            response = self.llm.chat.completions.create(
                model='openai/gpt-oss-20b',
                messages=[
                    {'role': 'system',
                     'content': "You summarize conversations. Write a concise summary "
                                "that keeps the key facts, names and decisions. "
                                "Do not answer any questions in the conversation."},
                    {'role': 'user', 'content': transcript}
                ]
            )
        except Exception as e:
            # If summarizing fails, keep the full history and carry on chatting
            print(f"(summarization failed, keeping full history: {e})")
            return

        self.summary = response.choices[0].message.content or ''

        # Summarizing costs tokens too, so count them
        if response.usage:
            self.total_tokens += response.usage.total_tokens
            self.input_token += response.usage.prompt_tokens
            self.output_token += response.usage.completion_tokens

        # New memory: system prompt, one summary message, then recent messages
        self.messages = [
            system_prompt,
            {'role': 'system',
             'content': f"Summary of the earlier conversation:\n{self.summary}"},
            *last_messages
        ]
        print("(summarization done)")

    def trim_mesage(self, max_number=4):
        if len(self.messages) < max_number:
            return

        system_messages = [m for m in self.messages if m["role"] == "system"]
        other_messages = [m for m in self.messages if m["role"] != "system"]
        trimmed_messages = other_messages[-max_number:]
        self.messages = [*system_messages, *trimmed_messages]

    def bot(self, message):
        # Add the user's question to the chat memory
        self.messages.append({
            'role': 'user',
            'content': message
        })

        # Send the full conversation to the model.
        # stream=True: the reply comes back in small chunks as it is generated,
        # instead of one complete response at the end.
        # include_usage: ask for token usage to be sent on the final chunk
        # (streamed responses don't include it otherwise).
        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages=self.messages,
            stream=True,
            stream_options={'include_usage': True}
        )

        chunks = []    # collects each piece of text so we can rebuild the full reply
        usage = None   # will hold the token usage once the final chunk arrives

        # Loop over the stream; each chunk holds a small piece of the reply
        for chunk in response:
            # delta.content is the new text in this chunk (can be empty/None,
            # e.g. on the first or last chunk)
            if chunk.choices and chunk.choices[0].delta.content:
                piece = chunk.choices[0].delta.content
                # Print immediately without a newline so the answer "types out"
                # live; flush forces it to show on screen right away
                print(piece, end='', flush=True)
                chunks.append(piece)

            # Usage arrives on the final chunk (Groq may also put it in x_groq)
            if getattr(chunk, 'usage', None):
                usage = chunk.usage
            elif getattr(chunk, 'x_groq', None) and getattr(chunk.x_groq, 'usage', None):
                usage = chunk.x_groq.usage

        # Move to a new line once the streamed answer is finished
        print()

        # Join all the pieces into the complete reply text
        responstext = ''.join(chunks)

        # Save the bot's full reply to chat memory so the next question
        # has the context of this answer

        self.messages.append(
            {
                'role': 'assistant',
                'content': responstext
            }
        )

        # self.trim_mesage()
        self.summarize_message()

        # Add this turn's token usage to the session totals (if it was sent)
        if usage:
            self.total_tokens += usage.total_tokens
            self.input_token += usage.prompt_tokens
            self.output_token += usage.completion_tokens
        return responstext

    def chat(self):
        # Tokenizer used to estimate how many tokens the user's input has
        # before we send it (cl100k_base is a common OpenAI encoding)
        encoding = tiktoken.get_encoding('cl100k_base')

        # Keep asking for input until the user quits or a limit is hit
        while True:
            user_input = input(
                "Ask and u shall recieve: (type q to terminate) ").strip().lower()

            # Exit the loop when the user types q
            if user_input == 'q':
                print('Bye Bye')
                break

            # Count the tokens in the user's question
            token_count = len(encoding.encode(user_input))
            print(f'totken count is {token_count}')

            # Reject questions that are too long (to save cost) and ask again
            if token_count > 15:
                print("you want to finish my money right, Oga try a shorter token")
                continue

            # Stop the chat once the session's token budget is used up.
            # (>= not ==: totals jump by a whole reply, so they rarely hit an exact number)
            if self.total_tokens >= self.TOKEN_BUDGET:
                print("nfutunately you excited the total token limit for today")
                break

            self.bot(user_input)  # streams its reply to the terminal

    def report(self):
        # Print the full conversation history (including the system prompt)
        # for message in self.messages:
        #     print(message)

        print(f"message count {len(self.messages)}")
        # Print total tokens used and the estimated cost.
        # Prices are per 1,000,000 tokens: input at 0.04, output at 0.08
        print(f"Consumed tokens: {self.total_tokens}")
        print(
            f"Total Cost {((self.input_token * 0.04) + (self.output_token * 0.08))/1000000}")


def main():
    bot = ChatBot()   # set up the client, system prompt and memory
    bot.chat()        # run the interactive chat loop
    bot.report()      # show the conversation and token/cost summary


# Only run main() when this file is executed directly, not when imported
if __name__ == "__main__":
    main()
