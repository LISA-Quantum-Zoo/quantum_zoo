# QZ-40. Приёмка ядра

Перед проверкой см. [архитектуру ядра](../architecture.md). В руководстве разобраны
трасса демонстрации, граница шага и различия между исходами активации.

**Приёмка неполная.** Воспроизведена локальная демонстрация на заданных ответах.
Техлид подтверждает готовность после проверки всех обязательных строк.
Научные допущения согласуются с руководителем отдельно. Разрешение на
публикацию и выводы о гипотезе из этих проверок не следуют.

## Контрольная сборка S

PowerShell 7, чистый клон с доступной историей PR. Из корня репозитория
получите версии #5–11 и #14–18 в порядке списка. В отдельном рабочем
дереве меняются только файлы этих задач. Не запускайте сборку в своей ветке.
Если git не находит указанный коммит, остановитесь и получите его из истории PR.

```powershell
git fetch origin '+refs/pull/*/head:refs/remotes/origin/pr/*'
git worktree add --detach ../accept40 8bb1839
Set-Location ../accept40
$versions = 'c636d18','c4fee27','c983c74','01172d6','59756f0','fb09102','0b484b1','36beeeb','cff02fa','df08f9b','18eb758','cc9b8ee'
foreach ($v in $versions) {
    $files = git diff --name-only 8bb1839 $v -- src tests docs examples requirements.txt
    if ($LASTEXITCODE) { throw $v }
    if ($files) { git restore --source=$v --worktree -- $files }
    if ($LASTEXITCODE) { throw $v }
}
if ((git hash-object src/quantum_zoo/cli.py) -ne (git rev-parse 18eb758:src/quantum_zoo/cli.py)) { throw 'CLI changed' }
$env:PYTHONPATH = "$PWD/src"
python -S -m quantum_zoo.cli run --scenario examples/six.json --output first
if ($LASTEXITCODE) { throw "first failed: $LASTEXITCODE" }
python -S -m quantum_zoo.cli run --scenario examples/six.json --output second --horizon 4
if ($LASTEXITCODE) { throw "second failed: $LASTEXITCODE" }
```

Для повторного прогона используйте новые имена каталогов. Проверено на
Python 3.13.7. Для CI базовая версия 3.12. Демонстрация обходится без
сервера и сторонних библиотек. Для T в активном окружении установите
`python -m pip install -r requirements-dev.txt` и выполните
`python -m pytest -q`. Результат S — 181 passed без пропусков.
Команды T ниже задают файлы относительно tests для повторной проверки.

Для совместной проверки S в CI и локально запускайте из корня сборки
следующий блок PowerShell 7. Число тестов относится только к этим версиям.
Даже если pytest вернул ноль, пропуск зависимого модуля прерывает проверку.

```powershell
python -m ruff check .
if ($LASTEXITCODE) { throw 'Ruff check failed' }
python -m ruff format --check .
if ($LASTEXITCODE) { throw 'Ruff format failed' }
python -m pytest -q --junitxml=integration.xml
if ($LASTEXITCODE) { throw 'Tests failed' }
$report = [xml](Get-Content -Raw integration.xml)
if ($report.SelectNodes('//testcase').Count -ne 181 -or $report.SelectNodes('//skipped').Count) {
    throw 'Incomplete integration suite'
}
```

## Проверка выходов V

Проверка привязана к six.json и запускается из корня S. На каждом шаге
сверяем все отправления с публикациями, входы с отправлениями прошлого
шага, затем пакеты, исходы и снимки всех шести узлов. Доставки за
горизонтом проверяем при отправке. Для отрицательной проверки в копии
first очистите одновременно `events[0].sent` и `events[1].arrivals`.
Проверка должна завершиться ошибкой на шаге 0.

```powershell
function Test-DemoRun($dir, $n) {
    $ErrorActionPreference = 'Stop'
    @'
import json
import sys
from pathlib import Path

folder, n = Path(sys.argv[1]), int(sys.argv[2])

def read(name):
    return json.loads((folder / (name + ".json")).read_text(encoding="utf-8"))

def check(actual, expected, field):
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise SystemExit(f"{folder}: unexpected {field}")

if n not in (3, 4):
    raise SystemExit("Expected 3 or 4 steps")
m = read("manifest")
scenario = json.loads(Path("examples/six.json").read_text(encoding="utf-8"))
scenario["horizon"] = n
check(m["scenario"], scenario, "scenario")
check(m["version"], "scripted-v1", "version")
check(m["last_step"], n - 1, "last_step")
check(read("summary"), {"status": "complete", "steps": n}, "summary")
events, states = read("events"), read("states")
check([len(events), len(states)], [n, n], "lengths")

agents = "ABCDEF"
revisions = dict.fromkeys(agents, 0)
arrivals = []
ids, messages = set(), set()
for t, (event, state) in enumerate(zip(events, states)):
    check(event["step"], t, "event step")
    check(event["arrivals"], arrivals, f"arrivals at {t}")
    inbox = {d["recipient"]: d for d in arrivals}
    slots = []
    for agent in agents:
        packet, action = [], "empty"
        if agent in inbox:
            packet = [inbox[agent]["delivery_id"]]
            action = "skipped" if agent == "C" else "forward"
            revisions[agent] += int(action == "forward")
        slots.append([agent, packet, action, revisions[agent]])
    check(event["slots"], slots, f"slots at {t}")
    seen = {a: {"seen": int(a == "A" or revisions[a])} for a in agents}
    check(state, dict(step=t, states=seen, revisions=revisions), f"state at {t}")

    publications = event["publications"]
    senders = ("A", "B", "D", "EF")[t]
    check([p["sender"] for p in publications], list(senders), f"senders at {t}")
    for p in publications:
        a, mid = p["sender"], p["message_id"]
        if not isinstance(mid, str) or not mid or mid in messages:
            raise SystemExit(f"Invalid message ID at {t}")
        messages.add(mid)
        parent = inbox[a]["message"]["message_id"] if t else None
        check(p, dict(message_id=mid, news_id="news", sender=a, sent_step=t,
                      parent_message_id=parent, body=dict(text="Open at noon", emotion="neutral")),
              f"publication by {a}")

    arrivals = event["sent"]
    targets = ("BC", "D", "EF", "")[t]
    check([d["recipient"] for d in arrivals], list(targets), f"targets at {t}")
    for d in arrivals:
        key = d["delivery_id"]
        if not isinstance(key, str) or not key or key in ids:
            raise SystemExit(f"Invalid delivery ID at {t}")
        ids.add(key)
        check(d["available_step"], t + 1, f"availability of {key}")
        check(d["message"], publications[0], f"message of {key}")
'@ | python -S - $dir $n
    if ($LASTEXITCODE) { throw "Invalid demo $dir ($LASTEXITCODE)" }
    "$dir scripted $n"
}
Test-DemoRun first 3
Test-DemoRun second 4
```

В копии second обнуление seen у E и F на шаге 3 отклонено. Отдельно
проверены и отклонены изменения каждой конечной ревизии. Для итоговой
приёмки приложите ссылки на прогоны с версиями и журналами.

На S получены first scripted 3 и second scripted 4. В копии first
переименование states.json в states.bak остановило V. Возврат файла
восстановил проверку. Это проверка состава демонстрации. Код CLI сверяется
с #17, где вызывается cli.react. Имя каталога и метка режима не доказывают
работу реальной модели. Для неё нужны фактическая фабрика, версия клиента,
модель и журнал вызовов. Без них результат остаётся демонстрацией.

## Матрица требований README

| Опыт | Вход и версия | Команда | Ожидается | Получено | Статус и открытый вопрос |
|---|---|---|---|---|---|
| Исходная классика | 8bb1839, Watts–Strogatz(100, 4, 0.1), seed графа 123 + изолированный узел (101 всего), seed симуляции 42, 40 шагов, dt=0.05 | T test_classical_baseline.py | Две реализации совпадают | 9/9 | Проверено в этих условиях. Расширенный эталон QZ-11 ждёт данных |
| Шаг и очередь | S, трассы #5 и #15 | T test_time_examples.py test_step.py | Видимость t+1, порядок завершения не влияет | Тесты прошли | Частично. Ядро проверяет QZ-27 |
| JSON и эмоция | S, примеры #6 и #8 | T test_message_contract.py contracts | Неверные сообщения отклоняются | Тесты прошли на заменителях | Частично. Группы агентов проверяют девять направлений QZ-35 |
| Новости и журнал | S, six.json | V | A на 0, C пропускает на 1, D видит на 2 | 3 и 4 снимка | Частично. Ядро добавляет произвольное время QZ-30 и снимки QZ-31 |
| Молчание и отбор | S, frequency v1 | T test_engine_policy.py test_transfer.py | Разные исходы, совпадение решений | 3/3, охват 5/5 и 3/5 | Частично. Техлид ждёт пилот QZ-37, оставляем full |
| Смешанная сеть | QZ-38, от 100 узлов | Нет запуска | Три реализации, единая LLM, память и профили | Нет свидетельства | Блокер. Сети и агенты проверяют обмен и лимит токенов |
| Однородные сети | QZ-39, три режима | Нет запуска | Сопоставимые входы и выгрузки | Нет свидетельства | Блокер. Эксперименты сверяют условия |
| Повтор по записи | QZ-34, журнал | Нет запуска | Без клиента восстановлены состояния | Есть только новый запуск | Блокер. Ядро проверяет воспроизведение |

## Передача

При независимой проверке #17 воспроизведены горизонты 3 и 4 через python -S.
В second проверьте manifest.last_step = 3 и состояния E и F на шаге 3.
Для окончательной передачи другой участник должен изменить время новости,
найти изменение в журнале и повторить исходный запуск по записи без сервера.
Пока источник фиксирован на 0. Зафиксируйте версию, команду, путь, затруднения
и повтор после исправлений. Не закрывайте приёмку до этого повтора и полного
подтверждения обязательных строк.
