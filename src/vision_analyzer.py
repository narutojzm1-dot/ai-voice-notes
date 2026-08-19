"""把一张截图发给本地 LM Studio 的视觉模型，识别关键内容 + 提取专有名词（当成简易 OCR 用）。"""

import base64
import logging

from openai import OpenAI

from .llm_common import parse_json_response

logger = logging.getLogger("voice_record.vision_analyzer")

_SYSTEM_PROMPT = "你是一个图片信息提取助手，只输出要求的 JSON，不要输出多余内容。"

_USER_PROMPT = """请看这张图片，完成两件事：
1. 用中文简要描述图片里的关键内容（如果图片里有文字，尽量准确抄录出来，类似 OCR）。
2. 找出图片里出现的专有名词（人名、机构名、产品名、地名、技术术语等），列成一个列表；没有就给空列表。

严格按下面的 JSON 格式输出，不要输出任何其它文字（不要用 markdown 代码块包裹）：
{"description": "关键内容描述", "terms": ["名词1", "名词2"]}
"""


def _guess_mime(image_path: str) -> str:
    ext = image_path.rsplit(".", 1)[-1].lower() if "." in image_path else "png"
    return {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png"}.get(ext, "image/png")


def analyze_image(
    image_path: str,
    base_url: str,
    api_key: str,
    model: str | None,
    request_timeout_s: float,
) -> dict | None:
    """成功返回 {"description": str, "terms": list[str]}；失败（模型没加载/请求异常/JSON解析失败）返回 None。"""
    try:
        with open(image_path, "rb") as f:
            image_b64 = base64.b64encode(f.read()).decode("ascii")
    except OSError:
        logger.exception("failed to read capture image: %s", image_path)
        return None

    client = OpenAI(base_url=base_url, api_key=api_key)
    resolved_model = model
    if not resolved_model:
        try:
            models = client.models.list()
            resolved_model = models.data[0].id if models.data else None
        except Exception:
            resolved_model = None
    if not resolved_model:
        logger.warning("LM Studio not reachable / no vision model loaded, skipping image analysis")
        return None

    data_url = f"data:{_guess_mime(image_path)};base64,{image_b64}"
    try:
        resp = client.chat.completions.create(
            model=resolved_model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _USER_PROMPT},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ],
            temperature=0.2,
            timeout=request_timeout_s,
        )
        content = resp.choices[0].message.content or ""
    except Exception:
        logger.exception("vision model request failed for %s", image_path)
        return None

    data = parse_json_response(content)
    if data is None:
        logger.warning("could not parse vision model JSON response: %s", content[:200])
        return None

    description = data.get("description")
    terms = data.get("terms")
    if not isinstance(description, str):
        description = None
    if not isinstance(terms, list):
        terms = []
    terms = [str(t).strip() for t in terms if str(t).strip()]
    return {"description": description, "terms": terms}
