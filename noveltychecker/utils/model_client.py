import os
from anthropic import Anthropic
from openai import OpenAI
from litellm import completion
import time
import asyncio


class BaseLLMClient:
    def chat(self, *args, **kwargs):
        raise NotImplementedError("Subclasses must implement this method.")

    async def a_chat(self, *args, **kwargs):
        return await asyncio.to_thread(self.chat, *args, **kwargs)


class OpenaiClient(BaseLLMClient):
    def __init__(self, keys):
        if isinstance(keys, str):
            self.keys = [keys]
        else:
            self.keys = keys
        self.key_id = 0
        self.api_key = os.getenv("AVALAI_API_KEY")
        if not self.api_key:
            raise ValueError("AVALAI_API_KEY not found in environment")
        self.client = OpenAI(api_key=self.api_key, base_url="https://api.avalai.ir/v1")

    def chat(
        self,
        messages,
        system_message=None,
        return_text=True,
        reduce_length=False,
        return_history=False,
        msg_history=[],
        *args,
        **kwargs,
    ):
        completion = ""
        new_msg = []
        max_retries = 3
        retry_count = 0
        base_wait_time = 1
        
        while retry_count < max_retries:
            try:
                if len(msg_history) != 0:

                    new_msg = (
                        msg_history + [{"role": "assistant", "content": messages}]
                        if isinstance(messages, str)
                        else msg_history + messages
                    )

                    completion = self.client.chat.completions.create(
                        messages=[
                            {"role": "system", "content": system_message},
                            *new_msg,
                        ],
                        *args,
                        **kwargs,
                        timeout=60,
                    )
                else:
                    if system_message:
                        new_msg = (
                            [{"role": "assistant", "content": messages}]
                            if isinstance(messages, str)
                            else messages
                        )
                        messages = [
                            {"role": "system", "content": system_message},
                            *new_msg,
                        ]
                    completion = self.client.chat.completions.create(
                        messages=messages, *args, **kwargs, timeout=60
                    )
                break  # Success, exit retry loop
                
            except Exception as e:
                error_str = str(e)
                if "This model's maximum context length is" in error_str:
                    return "ERROR::reduce_length"
                elif "rate_limit_exceeded" in error_str or "429" in error_str:
                    retry_count += 1
                    if retry_count < max_retries:
                        wait_time = base_wait_time * (2 ** (retry_count - 1))
                        print(f"Rate limited. Retrying in {wait_time}s (attempt {retry_count}/{max_retries})")
                        time.sleep(wait_time)
                    else:
                        print(f"Rate limit: Max retries ({max_retries}) exceeded")
                        print(e)
                        if return_history:
                            return "ERROR::rate_limit_exceeded", msg_history
                        return "ERROR::rate_limit_exceeded", None
                else:
                    print(e)
                    break

        if return_text:
            if completion != "":
                completion = completion.choices[0].message.content

        if return_history:
            new_msg = new_msg + [{"role": "assistant", "content": completion}]
            return completion, new_msg

        return completion, None

    def text(self, *args, return_text=True, reduce_length=False, **kwargs):
        try:
            completion = self.client.completions.create(*args, **kwargs)
        except Exception as e:
            if "This model's maximum context length is" in str(e):
                return "ERROR::reduce_length"
            time.sleep(0.1)
        if return_text:
            completion = completion.choices[0].text
        return completion

    async def a_chat(self, *args, **kwargs):
        return await asyncio.to_thread(self.chat, *args, **kwargs)

    async def a_text(self, *args, **kwargs):
        return await asyncio.to_thread(self.text, *args, **kwargs)


class ClaudeClient(BaseLLMClient):
    def __init__(self, key):

        self.client = Anthropic(api_key=key)

    def chat(
        self,
        messages,
        return_text=True,
        return_history=False,
        msg_history=[],
        max_tokens=300,
        *args,
        **kwargs,
    ):
        system = " ".join(
            [turn["content"] for turn in messages if turn["role"] == "system"]
        )
        messages = [turn for turn in messages if turn["role"] != "system"]
        if len(system) == 0:
            system = None

        if len(msg_history) != 0:
            new_msg_history = msg_history + messages
            completion = self.client.beta.messages.create(
                messages=new_msg_history,
                system=system,
                max_tokens=max_tokens,
                *args,
                **kwargs,
            )

        else:
            completion = self.client.beta.messages.create(
                messages=messages, system=system, max_tokens=max_tokens, *args, **kwargs
            )
        if return_text:
            completion = completion.content[0].text
        if return_history:
            new_msg_history = new_msg_history + [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": completion,
                        }
                    ],
                }
            ]
            return completion, new_msg_history
        return completion, None

    def text(self, max_tokens=None, return_text=True, *args, **kwargs):
        completion = self.anthropic.beta.messages.create(
            max_tokens_to_sample=max_tokens, *args, **kwargs
        )
        if return_text:
            completion = completion.completion
        return completion

    async def a_chat(self, *args, **kwargs):
        return await asyncio.to_thread(self.chat, *args, **kwargs)

    async def a_text(self, *args, **kwargs):
        return await asyncio.to_thread(self.text, *args, **kwargs)


class LitellmClient(BaseLLMClient):
    def __init__(self, key):
        self.api_key = key

    def chat(self, *args, return_text=True, **kwargs):

        response = completion(api_key=self.api_key, *args, **kwargs)
        if return_text:
            return response.choices[0].message.content
        return response

    async def a_chat(self, *args, return_text=True, **kwargs):
        return await asyncio.to_thread(
            self.chat, *args, return_text=return_text, **kwargs
        )


def get_llm_client(model_name):
    if (
        model_name.startswith("gpt")
        or model_name.startswith("o3-mini")
        or model_name.startswith("o1")
        or model_name.startswith("deepseek")
    ):
        api_key = os.getenv("AVALAI_API_KEY")
        return OpenaiClient(api_key)
    elif model_name.startswith("claude"):
        api_key = os.getenv("ANTHROPIC_API_KEY")
        return ClaudeClient(api_key)
    elif model_name.startswith("litellm"):
        api_key = os.getenv("LITELLM_API_KEY")
        return LitellmClient(api_key)
    else:
        raise ValueError(f"Unsupported model name: {model_name}")
