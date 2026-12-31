# QZ-40. Приёмка ядра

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
$versions = 'c636d18','c4fee27','c983c74','01172d6','59756f0','fb09102','0b484b1','52b97be','eba3e01','df08f9b','18eb758','cc9b8ee'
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
`python -m pytest -q`. Результат S — 173 passed без пропусков.
Команды T ниже задают файлы относительно tests для повторной проверки.

## Проверка выходов V

```powershell
function Test-DemoRun($dir, $n) {
    $ErrorActionPreference = 'Stop'
    $m = Get-Content -Raw "$dir/manifest.json" | ConvertFrom-Json
    $s = Get-Content -Raw "$dir/summary.json" | ConvertFrom-Json
    $e = Get-Content -Raw "$dir/events.json" | ConvertFrom-Json
    $v = Get-Content -Raw "$dir/states.json" | ConvertFrom-Json
    if ($m.version -ne 'scripted-v1' -or $m.scenario.agent_mode -ne 'scripted' -or
        $m.scenario.allow_remote -ne $false -or $m.last_step -ne ($n-1) -or
        $s.status -ne 'complete' -or $s.steps -ne $n -or
        $e.Count -ne $n -or $v.Count -ne $n -or
        $e[0].publications[0].sender -ne 'A' -or $e[1].slots[2][2] -ne 'skipped' -or
        $v[2].states.D.seen -ne 1) { throw "Incomplete demo: $dir" }
    $senders = 'A','B','D','E,F'
    for ($i = 0; $i -lt $n; $i++) {
        if ($e[$i].step -ne $i -or $v[$i].step -ne $i -or
            ($e[$i].publications.sender -join ',') -cne $senders[$i]) {
            throw "Unexpected step or publications at $i"
        }
        foreach ($p in $e[$i].publications) {
            if ($i -gt 0 -and $p.parent_message_id -cne $e[$i-1].publications[0].message_id) {
                throw "Wrong parent at $i"
            }
        }
    }
    if ($n -eq 4) {
        foreach ($a in 'E','F') {
            if ($v[3].states.$a.seen -ne 1 -or $v[3].revisions.$a -ne 1) {
                throw "Wrong final state or revision for $a"
            }
        }
    }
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
