"""Local streaming benchmark following the QZ-8 protocol."""

import argparse
import asyncio
import csv
import hashlib
import json
import platform
import re
from contextlib import contextmanager
from pathlib import Path
from statistics import quantiles
from time import perf_counter

from .extract import FIELDS

LEVELS = (1, 4, 8, 16, 32, 64, 128)
MODELS = {"vllm": "qwen3.5-4b", "ollama": "qwen3.5:4b"}
URLS = {
    "vllm": "http://127.0.0.1:8000/v1/chat/completions",
    "ollama": "http://127.0.0.1:11435/api/chat",
}


def messages(profile, i):
    if profile == "A":
        system = (
            "Выбери действие reply или skip. Верни только JSON с полями "
            "action, target_id и text. Сохрани номер адресата. Пиши кратко."
        )
        user = f"Адресат {i}. Соседи спрашивают, открыт ли зал {i % 7} после ремонта. Ты видел объявление об открытии."
    else:
        system = (
            "Ты житель города, в котором соседи обсуждают обновление общественных пространств. "
            "Одна часть жителей хочет открыть больше площадок у дома, другая просит сохранить "
            "тихие дворы. Бюджет на этот месяц ограничен. Горсовет собирает предложения "
            "до пятницы, затем опубликует предварительный план. В каждой группе есть жители, "
            "которые давно знают друг друга, и новые участники. У них разные интересы и разный "
            "опыт общения с администрацией. Газета перепечатывает часть новостей из районных чатов. "
            "В обсуждениях часто путают предварительные решения с утвержденными. "
            "Личные сообщения доступны только тебе. Не раскрывай их содержание публично. "
            "Сопоставь просьбу адресата с сообщениями ленты, обрати внимание на их источники. "
            "Уточни, что известно о графике работ, и укажи, что еще стоит проверить. "
            "Учитывай свое отношение к шуму, привычки и опыт прошлых обсуждений. "
            "Ты можешь согласиться с собеседником, усомниться в его доводах, задать вопрос "
            "или предложить конкретный шаг. Не придумывай принятых решений и не приписывай "
            "другим участникам намерений. Отвечай от первого лица, как в районном чате. "
            "Дай один короткий ответ адресату в двух-трех предложениях без анализа и заголовка."
        )
        posts = [
            "В библиотеке показали схему нового сквера. На ней пока нет освещения, а дорожка к остановке проходит прямо через детскую площадку. Кто уточнит детали?",
            "Вчера на встрече говорили о пробном открытии зала по выходным. Не нашел на сайте никаких документов о расписании. Поделитесь ссылкой, если она есть.",
            "Мы собирали подписи за ремонт старой сцены. Подрядчик обещал закончить к лету, но из-за дождей сроки могут сдвинуться. Ждем ответа от управы.",
            "Утром привезли скамейки и ограждения. Соседи решили, что парковку закроют уже в среду. Официального сообщения на стенде пока нет.",
            "Родители из соседнего дома просят открыть спортивную секцию для школьников. Они готовы вести занятия сами, если найдут свободное помещение.",
            "Вчера на площади проверяли звук после девяти вечера. У нас в доме было слышно даже с закрытыми окнами. Можно ли ограничить время репетиций?",
            "Сегодня в газете написали о переносе остановки к школе. В исходном сообщении транспортного отдела пока говорится только об обсуждении маршрута.",
            "Совет дома собирает пожелания по тихим зонам. В прошлый раз часть анкет не дошла до комиссии, поэтому в этот раз попросим подтверждение.",
        ]
        private = [
            "Ты был на собрании в прошлом месяце. Помнишь, кто обещал прислать уточненный график и был ли разговор о занятиях вечером?",
            "Слышала от знакомых, что работы уже согласованы, но не знаю, откуда информация. Не ссылайся на меня, пожалуйста.",
            "Стоит ли нам идти на встречу в четверг или лучше дождаться публикации плана? Хочу понять, сможем ли мы повлиять на часы работы.",
        ]
        role = ("учитель", "музыкант", "пенсионер", "врач")[i % 4]
        user = f"Ты {role}, житель дома {i}, любишь тихие вечера. Лента:\n"
        user += "\n".join(f"Житель {i + j + 1}: {post}" for j, post in enumerate(posts))
        user += (
            "\nЛичные сообщения:\n"
            + "\n".join(private)
            + f"\nОтветь жителю {i + 9} на последнее сообщение."
        )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def payload(engine, profile, prompt):
    limit = 96 if profile == "A" else 200
    data = {"model": MODELS[engine], "messages": prompt, "stream": True}
    options = {"temperature": 0, "top_p": 1}
    if engine == "vllm":
        return dict(
            data,
            **options,
            max_tokens=limit,
            stream_options={"include_usage": True},
            chat_template_kwargs={"enable_thinking": False},
        )
    options.update(
        num_ctx=4096,
        num_predict=limit,
        top_k=1,
        seed=42,
        repeat_penalty=1.0,
        presence_penalty=0,
        frequency_penalty=0,
    )
    return dict(data, think=False, options=options)


def valid_json(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text[:-3], flags=re.I)
    try:
        value = json.loads(text)
    except ValueError:
        return False
    return isinstance(value, dict) and "action" in value


async def parse(lines, engine, start):
    parts = []
    first = last = usage = None
    finished = False
    async for line in lines:
        if not line.strip():
            continue
        if engine == "vllm":
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                finished = True
                break
            event = json.loads(data)
            if event.get("usage"):
                usage = event["usage"]
            choices = event.get("choices")
            chunk = choices[0]["delta"].get("content") if choices else None
        else:
            event = json.loads(line)
            chunk = event.get("message", {}).get("content")
            if event.get("done"):
                finished = True
                usage = {
                    "prompt_tokens": event["prompt_eval_count"],
                    "completion_tokens": event["eval_count"],
                }
        if "error" in event:
            raise ValueError("server error")
        if chunk:
            last = perf_counter()
            if first is None:
                first = last
            parts.append(chunk)
        if finished:
            break
    if not finished or not usage:
        raise ValueError("incomplete stream or usage")
    text = "".join(parts)
    if not text.strip():
        return {"status": "empty"}
    inp, out = usage["prompt_tokens"], usage["completion_tokens"]
    if type(inp) is not int or type(out) is not int or inp < 0 or out < 1:
        raise ValueError("invalid counters")
    return dict(
        status="ok",
        inp=inp,
        out=out,
        ttft=first - start,
        e2e=perf_counter() - start,
        tpot=1000 * (last - first) / (out - 1) if out > 1 else None,
        valid=valid_json(text),
    )


async def batch(client, engine, requests, concurrency, timeout):
    import httpx

    slots = asyncio.Semaphore(concurrency)

    async def send(body):
        async with slots:
            start = perf_counter()
            try:
                async with asyncio.timeout(timeout):
                    async with client.stream(
                        "POST", URLS[engine], json=body
                    ) as response:
                        response.raise_for_status()
                        return await parse(response.aiter_lines(), engine, start)
            except (TimeoutError, httpx.TimeoutException):
                return {"status": "timeout"}
            except (
                httpx.HTTPError,
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
                IndexError,
            ) as exc:
                return {"status": "error", "reason": type(exc).__name__}

    start = perf_counter()
    results = await asyncio.gather(*(send(body) for body in requests))
    return results, perf_counter() - start


def summarize(engine, profile, c, results, elapsed, peak):
    ok = [r for r in results if r["status"] == "ok"]
    n = len(ok)
    inp = sum(r["inp"] for r in ok)
    out = sum(r["out"] for r in ok)
    bad = [r["status"] for r in results if r["status"] != "ok"]
    row = dict(
        engine={"vllm": "vLLM", "ollama": "Ollama"}[engine],
        profile=profile,
        concurrency=c,
        n=len(results),
        success_pct=100 * n / len(results),
        errors=bad.count("error"),
        timeouts=bad.count("timeout"),
        empty=bad.count("empty"),
        req_s=n / elapsed,
        out_tok_s=out / elapsed,
        total_tok_s=(inp + out) / elapsed,
        mean_in=inp / n if n else None,
        mean_out=out / n if n else None,
        peak_mib=peak,
        json_pct=100 * sum(r["valid"] for r in ok) / n
        if profile == "A" and n
        else None,
    )
    for name in ("ttft", "tpot", "e2e"):
        values = [r[name] for r in ok if r[name] is not None]
        pct = quantiles(values, n=100, method="inclusive") if len(values) > 1 else None
        unit = "ms" if name == "tpot" else "s"
        for p in [50, 95] if name == "tpot" else [50, 95, 99]:
            row[f"{name}_p{p}_{unit}"] = pct[p - 1] if pct else next(iter(values), None)
    return {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}


@contextmanager
def memory(enabled):
    samples = []
    if not enabled:
        yield samples
        return
    import pynvml

    pynvml.nvmlInit()
    try:
        device = pynvml.nvmlDeviceGetHandleByIndex(0)
        loop = asyncio.get_running_loop()

        def sample():
            nonlocal timer
            samples.append(pynvml.nvmlDeviceGetMemoryInfo(device).used // 2**20)
            timer = loop.call_later(0.05, sample)

        timer = None
        sample()
        try:
            yield samples
        finally:
            timer.cancel()
    finally:
        pynvml.nvmlShutdown()


def inputs(path, profiles, count):
    if not path:
        return {p: [messages(p, i) for i in range(count)] for p in profiles}
    prompts = {p: [] for p in profiles}
    for line in path.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        if item["profile"] in prompts:
            prompt = item["messages"]
            if (
                not isinstance(prompt, list)
                or not prompt
                or not all(
                    m["role"] in ("system", "user", "assistant")
                    and isinstance(m["content"], str)
                    for m in prompt
                )
            ):
                raise ValueError("Invalid messages")
            prompts[item["profile"]].append(prompt)
    if any(len(group) < count for group in prompts.values()):
        raise ValueError(f"Need {count} inputs per selected profile")
    return prompts


def plan(levels, smoke):
    if smoke:
        return [(1, 2, 1)]
    return [(c, max(100, 4 * c), min(8, c)) for c in levels]


async def run(args):
    import httpx

    engine, directory = args.engine, args.out_dir
    levels = plan(args.concurrency, args.smoke)
    prompts = inputs(args.inputs, args.profiles, sum(n + w for _, n, w in levels))
    metadata = dict(
        engine=engine,
        url=URLS[engine],
        profiles=args.profiles,
        levels=levels,
        input_type="jsonl" if args.inputs else "synthetic",
        input_sha256=hashlib.sha256(
            json.dumps(prompts, sort_keys=True).encode()
        ).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        python=platform.python_version(),
        system=platform.platform(),
        httpx=httpx.__version__,
        timeout_s=300,
        nvml_gpu0=args.vram,
        parameters={p: payload(engine, p, []) for p in args.profiles},
    )
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    limit = max(c for c, _, _ in levels)
    limits = httpx.Limits(max_connections=limit, max_keepalive_connections=limit)
    failed = False
    async with httpx.AsyncClient(
        limits=limits, timeout=None, trust_env=False
    ) as client:
        with (directory / "summary.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS + ["empty"])
            writer.writeheader()
            for profile in args.profiles:
                group = iter(prompts[profile])
                for c, n, w in levels:
                    bodies = [
                        payload(engine, profile, next(group)) for _ in range(w + n)
                    ]
                    warm, _ = await batch(client, engine, bodies[:w], c, 300)
                    for result in warm:
                        if result["status"] != "ok":
                            raise SystemExit(
                                f"Warmup failed ({profile}, c={c}): {result}"
                            )
                    with memory(args.vram) as samples:
                        results, elapsed = await batch(
                            client, engine, bodies[w:], c, 300
                        )
                    row = summarize(
                        engine, profile, c, results, elapsed, max(samples, default=None)
                    )
                    with (directory / f"{profile}-{c}.jsonl").open("w") as log:
                        for i, result in enumerate(results):
                            log.write(
                                json.dumps(dict(index=i, elapsed_s=elapsed, **result))
                                + "\n"
                            )
                    writer.writerow(row)
                    file.flush()
                    print(
                        profile,
                        c,
                        row["req_s"],
                        "req/s",
                        row["success_pct"],
                        "% OK",
                        flush=True,
                    )
                    failed |= row["success_pct"] < 100
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=MODELS, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, help="JSONL with profile and messages")
    parser.add_argument("--profiles", choices=["A", "B"], nargs="+", default=["A", "B"])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--smoke", action="store_true", help="Only two measured requests per profile"
    )
    mode.add_argument(
        "--concurrency", type=int, choices=LEVELS, nargs="+", default=LEVELS
    )
    parser.add_argument("--vram", action="store_true", help="Sample NVML on GPU 0")
    args = parser.parse_args()
    for values in (args.profiles, args.concurrency):
        if len(set(values)) != len(values):
            parser.error("Duplicate profile or concurrency")
    if args.out_dir.exists():
        parser.error("Use a new output directory")
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
