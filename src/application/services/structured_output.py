from __future__ import annotations

from typing import Any, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel


T = TypeVar("T", bound=BaseModel)


def build_structured_output_prompt(*, prompt_text: str, schema: type[T]) -> PromptTemplate:
    parser = PydanticOutputParser(pydantic_object=schema)
    return PromptTemplate(
        template="{prompt_text}\n\n{format_instructions}\n\n{query}\n",
        input_variables=["query"],
        partial_variables={
            "prompt_text": prompt_text,
            "format_instructions": parser.get_format_instructions(),
        },
    )


def invoke_structured_output(
    *,
    llm: BaseChatModel | Any,
    prompt_text: str,
    query: str,
    schema: type[T],
) -> T:
    parser = PydanticOutputParser(pydantic_object=schema)
    prompt = build_structured_output_prompt(prompt_text=prompt_text, schema=schema)
    raw_response = llm.invoke(prompt.format(query=query))
    return parser.parse(_extract_text(raw_response))


def _extract_text(response: object) -> str:
    content = response.content if isinstance(response, BaseMessage) else response

    if isinstance(content, BaseModel):
        return content.model_dump_json()

    if isinstance(content, list):
        text_parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text_parts.append(str(item.get("text", "")))
            elif isinstance(item, dict) and "text" in item:
                text_parts.append(str(item["text"]))
            else:
                text_parts.append(str(item))
        return "".join(text_parts)

    if not isinstance(content, str):
        raise TypeError(f"Unsupported structured output type: {type(content)!r}")

    return content
