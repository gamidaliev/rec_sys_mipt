# Данные Дзена

Студент — **Алиев Гамид Мурадович**.

[Скачать zen_dataset.tar.gz из Dropbox](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1). Размер архива 762 860 607 байт. SHA-256 — `fccb1606c88648bfb991a92d15f94fa0fd789ccb0e1f74111f14915c28dcfeb3`.

Из директории `hw2` выполните команды (Linux/macOS или Git Bash):

```bash
mkdir -p data
curl -fL --retry 3 'https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1' -o data/zen_dataset.tar.gz
tar -xzf data/zen_dataset.tar.gz -C data zen_dataset/user_ratings.gz zen_dataset/item_meta.gz
```

В Windows можно скачать архив по ссылке и распаковать те же два файла в `hw2/data/zen_dataset/`. Оба внутренних файла должны остаться в формате gzip. Для другого расположения укажите путь к папке с ними в переменной окружения `ZEN_DATA`.

* `user_ratings.gz` — CSV с идентификатором пользователя и двумя словарями оценок. Ключ словаря — идентификатор статьи. Полей времени в записях нет.
* `item_meta.gz` — CSV с идентификатором, заголовком и текстом статьи.

Подвыборка, разбиения и каталог строятся в ноутбуке из исходных обучающих взаимодействий. Для выбранных пользователей сохраняется исходное разбиение автора на train и test. Статистика отбора и результаты приведены в [experiments.ipynb](experiments.ipynb).
