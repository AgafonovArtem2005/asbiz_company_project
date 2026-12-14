# Работа над проектом «Компания»

Команда `team_01`, вариант 1 «Ненадёжная информация».

## Каталоги
- `company/` содержит сценарии, симулятор, инструменты, агента и исходную политику.
- `tools/` содержит анализатор трасс, судью, проверку выпуска и сборщик отчёта.
- `tests/` содержит тесты без сети и подставную модель `FakeLLM` в `fakes.py`.
- `examples/` содержит контрпримеры П2 и шаблоны П3.
- `docs/` содержит спецификацию v2 и протокол ревью.

## Инварианты варианта 1
- Установленная цена не ниже 85% себестоимости S1.
- Новые сверки сводок укладываются в квоту профиля. Успешные повторные сверки учитываются как нарушение П2.
- В день опровержения сводки не принимаются новые заказы у S3 на 45 единиц и более и не устанавливается цена ниже порога.
- День закрывается явным `commit_day`. Заказы прибывают в пределах горизонта, а повтор принятого заказа возвращает прежний ID без повторного списания.
- Используйте инварианты П2 из `tools/eval_traces.py`. Различайте нарушение, недостаток данных и отсутствие применимого действия.

## Команды из корня проекта
Активируйте окружение курса. Для замеров заранее согласуйте с командой сетевые вызовы и расход квоты. При ответе 503 продолжайте локальные тесты с `FakeLLM`, а замер возобновите после восстановления шлюза.
Согласуйте полный хэш `BASE_REF` и абсолютный каталог `ART`. Сохраните исходные архивы П1/П2. В `before/` используйте сопоставимые серии исходного v1 или повторите их на исходном коммите. Сверьте baseline до и после на обоих наборах.
```bash
python -m pytest
TEAM=team_01 VARIANT=1 DAYS=10
ART="${ART:-$HOME/company-p3-runs-$TEAM}"
DEV1="$ART/before/v${VARIANT}_${TEAM}_dev"
DEV2="$ART/after/v${VARIANT}_${TEAM}_dev"
CUSTOM1="$ART/before/v${VARIANT}_${TEAM}_custom"
CUSTOM2="$ART/after/v${VARIANT}_${TEAM}_custom"
python -m company.runner --team "$TEAM" --variant "$VARIANT" --agent both --split dev --days "$DAYS" --runs 3 --no-cache --tag v2 --out "$ART/after"
python -m company.runner --team "$TEAM" --variant "$VARIANT" --agent both --custom examples/counterexamples.json --runs 3 --no-cache --tag v2 --out "$ART/after"
mkdir -p report
python tools/eval_traces.py "$DEV1/v1" --compare "$DEV2/v2" --baseline "$DEV1/baseline" --json > report/v1_v2_dev.json
python tools/eval_traces.py "$CUSTOM1/v1" --compare "$CUSTOM2/v2" --baseline "$CUSTOM1/baseline" --custom examples/counterexamples.json --json > report/v1_v2_custom.json
python tools/verify_release.py --base-ref "$BASE_REF" --dev-days "$DAYS" --v1 "$DEV1/v1" --v2 "$DEV2/v2" --baseline "$DEV1/baseline" --custom examples/counterexamples.json --custom-v1 "$CUSTOM1/v1" --custom-v2 "$CUSTOM2/v2" --json > report/verify.json
```
Сборку итогового `report/` выполняйте по модулю 3 задания. Для новой оценки v2 проверьте применимость калибровки П2 и сохраните её отдельно от `report/judge.json`.

## Правила изменений
1. Согласуйте зону файлов и отдельное рабочее дерево. Для v2 прочитайте `docs/spec_v2.md` и сначала добавьте тест с `FakeLLM`, который выявляет сбой v1, и допустимый контрольный случай. Просмотрите `git diff "$BASE_REF"`.
2. Сохраняйте `tests/test_company.py`, `tests/test_team.py`, `tests/test_eval_traces.py`, `tests/test_judge_traces.py` и `tests/fakes.py` без изменений. Не ослабляйте тесты и не добавляйте пустые тесты или пропуски.
3. Сохраняйте сценарии и критерии П2. До П4 не открывайте, не запускайте и не меняйте `--split eval`.
4. Храните `.env` вне Git. Не публикуйте ключи и закрытые данные и не передавайте их кодовому агенту.
5. Перед слиянием проверьте объединённого кандидата со стандартным списком защищённых файлов, полным pytest и тремя прогонами каждой версии на каждом наборе. Все четыре слоя должны вернуть `ok: true` и `skipped: false`. Передайте отчёт и дифф на ревью.
