# Fashion-MNIST Web Service

Веб-сервис для классификации изображений одежды (датасет Fashion-MNIST, 10 классов) на базе сверточной нейронной сети (PyTorch) и Flask.

Проект делает полный цикл: загрузка изображения пользователем -> предобработка под формат MNIST -> инференс CNN -> результат в веб-интерфейсе и через API.

## Что умеет сервис

- Загрузка изображения (drag-and-drop / выбор файла / вставка из буфера).
- Предобработка изображения под Fashion-MNIST: grayscale 28x28, инверсия при светлом фоне, центровка объекта.
- Предсказание класса одежды + уверенность + топ-3 вариантов.
- Вероятности по всем 10 классам.
- Показ обработанного изображения (то, что увидела модель).
- API: `GET /api/health`, `POST /api/predict`.

## Классы

| ID | Класс | ID | Класс |
|---:|---|---:|---|
| 0 | Футболка / топ | 5 | Сандалии |
| 1 | Брюки | 6 | Рубашка |
| 2 | Пуловер | 7 | Кроссовок |
| 3 | Платье | 8 | Сумка |
| 4 | Пальто | 9 | Ботинок |

## Стек

- Python 3.11+ (проверено на 3.12)
- PyTorch, torchvision
- Flask + Gunicorn
- Nginx (reverse proxy)
- Let's Encrypt (Certbot) для SSL
- HTML/CSS/JS (фронтенд)

## Структура проекта

```text
.
├── app.py                  # Flask-приложение, роуты / и /api/*
├── train.py                # Обучение/оценка модели
├── requirements.txt        # Python-зависимости
├── src/
│   ├── model.py            # Архитектура CNN (FashionCNN)
│   ├── preprocessing.py    # Предобработка пользовательских изображений
│   └── inference.py        # Загрузка модели и predict()
├── templates/index.html    # Веб-интерфейс
├── static/                 # CSS/JS/примеры изображений
├── models/                 # Готовая модель и метрики
│   ├── fashion_mnist_cnn.pth
│   ├── metrics.json
│   └── classes.json
├── tests/                  # unit-тесты
├── notebooks/              # ноутбук
├── docs/                   # графики/матрица ошибок
└── deploy/                 # готовые конфиги для деплоя
    ├── nginx/fastionlens.vorune.shop.http.conf
    ├── nginx/fastionlens.vorune.shop.https.conf
    ├── systemd/fashion-mnist.service
    └── deploy.sh
```

## Модель

Небольшая CNN:

```text
Input 28x28x1
-> Conv2D(32, 3x3, ReLU) -> MaxPool(2x2)
-> Conv2D(64, 3x3, ReLU) -> MaxPool(2x2)
-> Flatten (3136)
-> Dense(128, ReLU)
-> Dense(10, Softmax)
```

Параметров: **421 642**.

Метрики (из `models/metrics.json`):
- Test accuracy: **91.39%**
- Best validation accuracy: **92.03%**
- Test loss: **0.2352**
- Эпох: 5

## Локальный запуск (Windows / Linux)

Требуется Python 3.11+.

```bash
# клонирование
git clone https://github.com/SiDiNi/fashion-mnist.git
cd fashion-mnist

# виртуальное окружение
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux/macOS:
# source venv/bin/activate

# зависимости
python -m pip install --upgrade pip
pip install -r requirements.txt

# запуск
python app.py
```

Открыть: http://127.0.0.1:5000

> Важно: установка зависимостей выполняется командой `pip install -r requirements.txt` (флаг `-r` обязателен).

## Переобучение модели (опционально)

```bash
python train.py
# или с параметрами
python train.py --epochs 8 --batch-size 64 --lr 0.001 --augment
```

Датасет Fashion-MNIST скачается автоматически в `data/` (папка в `.gitignore`).

## Тесты

```bash
python -m unittest discover -s tests -v
```

---

## Деплой на сервер (Ubuntu 22.04/24.04) + домен + Let's Encrypt SSL

Рабочая схема для продакшена: **Gunicorn** (приложение) + **Nginx** (reverse proxy) + **Let's Encrypt/Certbot** (SSL).

Домен проекта: **`fastionlens.vorune.shop`**  
Готовые конфиги уже лежат в папке [`deploy/`](deploy/).

### 0. Что должно быть заранее

- VPS с Ubuntu 22.04/24.04 (рекомендуется 2 GB RAM).
- Домен `fastionlens.vorune.shop` с **A-записью** на публичный IP сервера.
- Открыты порты: `22`, `80`, `443`.
- Доступ по SSH.

Проверка DNS (должен вернуть IP вашего сервера):

```bash
ping fastionlens.vorune.shop
```

### 1. Подготовка сервера

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3 python3-venv python3-pip nginx certbot python3-certbot-nginx ufw git

sudo ufw allow OpenSSH
sudo ufw allow 'Nginx Full'
sudo ufw --force enable
sudo ufw status
```

### 2. Размещение проекта на сервере

Важно: проект должен лежать так, чтобы в рабочей директории были `app.py`, `requirements.txt`, `src/`, `models/`.

```bash
sudo mkdir -p /opt/fashion-mnist
sudo chown -R $USER:$USER /opt/fashion-mnist
git clone https://github.com/SiDiNi/fashion-mnist.git /opt/fashion-mnist
cd /opt/fashion-mnist
ls -la
```

### 3. Виртуальное окружение и зависимости

```bash
cd /opt/fashion-mnist
python3 -m venv venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install -r requirements.txt
./venv/bin/pip install gunicorn
```

Проверка:

```bash
cd /opt/fashion-mnist
./venv/bin/python -c "from app import app; print('ok')"
```

### 4. Systemd-сервис (Gunicorn)

```bash
sudo mkdir -p /var/log/fashion-mnist
sudo chown -R $USER:$USER /var/log/fashion-mnist

sudo cp /opt/fashion-mnist/deploy/systemd/fashion-mnist.service /etc/systemd/system/fashion-mnist.service
sudo sed -i "s/^User=.*/User=$USER/" /etc/systemd/system/fashion-mnist.service
sudo sed -i "s/^Group=.*/Group=$USER/" /etc/systemd/system/fashion-mnist.service

sudo systemctl daemon-reload
sudo systemctl enable --now fashion-mnist
sudo systemctl status fashion-mnist --no-pager
```

Проверка локально:

```bash
curl -s http://127.0.0.1:8000/api/health
```

Ожидаемый ответ: JSON с `"ok": true`.

### 5. Nginx (HTTP, подготовка к выдаче сертификата)

```bash
sudo cp /opt/fashion-mnist/deploy/nginx/fastionlens.vorune.shop.http.conf /etc/nginx/sites-available/fashion-mnist
sudo ln -sf /etc/nginx/sites-available/fashion-mnist /etc/nginx/sites-enabled/fashion-mnist
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t
sudo systemctl reload nginx
```

Проверка:

```bash
curl -I http://fastionlens.vorune.shop
```

### 6. SSL-сертификат Let's Encrypt (HTTPS)

Выпускаем сертификат и автоматически включаем HTTPS + редирект HTTP -> HTTPS:

```bash
sudo certbot --nginx -d fastionlens.vorune.shop
```

Во время выполнения certbot:
- укажите email;
- согласитесь с условиями;
- выберите редирект на HTTPS.

Проверка:

```bash
sudo certbot certificates
curl -I https://fastionlens.vorune.shop
curl -s https://fastionlens.vorune.shop/api/health
```

### 7. Автопродление сертификата

```bash
sudo systemctl status certbot.timer --no-pager
sudo certbot renew --dry-run
```

Сертификат Let's Encrypt действует 90 дней и продлевается автоматически.

### 8. Итоговая проверка

- [ ] `https://fastionlens.vorune.shop` открывается.
- [ ] `http://fastionlens.vorune.shop` редиректит на HTTPS.
- [ ] Загрузка изображения в UI работает.
- [ ] `https://fastionlens.vorune.shop/api/health` возвращает `"ok": true`.
- [ ] `sudo systemctl status fashion-mnist` — active (running).
- [ ] `sudo systemctl status nginx` — active (running).

---

## Обновление деплоя

```bash
cd /opt/fashion-mnist
git pull
./venv/bin/pip install -r requirements.txt
sudo systemctl restart fashion-mnist
sudo systemctl status fashion-mnist --no-pager
```

## Полезные команды

```bash
# логи приложения
sudo journalctl -u fashion-mnist -f
sudo tail -n 100 /var/log/fashion-mnist/error.log

# логи nginx
sudo tail -n 100 /var/log/nginx/fashion-mnist.error.log

# перезапуск
sudo systemctl restart fashion-mnist
sudo systemctl reload nginx
```

## Troubleshooting (частые ошибки)

### `pip install requirements.txt` -> ошибка
Нужен флаг `-r`:
```bash
pip install -r requirements.txt
```

### `ERROR: Could not open requirements file ... requirements.txt`
Вы не в корне проекта. Проверьте:
```bash
pwd
ls -la
```
В каталоге должны быть `app.py` и `requirements.txt`. Если проект скопирован во вложенную папку — перейдите в неё или перенесите файлы в `/opt/fashion-mnist`.

### `ModuleNotFoundError: No module named 'app'`
Gunicorn запущен не из каталога проекта или проект лежит не там, где указан `WorkingDirectory`.
```bash
ls -la /opt/fashion-mnist/app.py
sudo systemctl cat fashion-mnist
```

### `Connection in use ... 127.0.0.1:8000` / `Address already in use`
Порт 8000 уже занят (обычно уже запущен systemd-сервис).
```bash
sudo ss -ltnp | grep :8000
sudo systemctl status fashion-mnist --no-pager
```
Не запускайте второй gunicorn вручную, если сервис уже работает через systemd.

### `502 Bad Gateway` (Nginx)
Приложение не отвечает на `127.0.0.1:8000`:
```bash
sudo systemctl status fashion-mnist --no-pager
curl -s http://127.0.0.1:8000/api/health
sudo tail -n 100 /var/log/fashion-mnist/error.log
```

### Certbot не может выпустить сертификат
Проверьте:
- DNS A-запись домена указывает на IP сервера;
- порт 80 открыт из интернета;
- `server_name` в Nginx = `fastionlens.vorune.shop`;
- `sudo nginx -t` проходит без ошибок.

### 413 / ошибка загрузки большого файла
Лимит 10 МБ задан и в Flask (`MAX_CONTENT_LENGTH`), и в Nginx (`client_max_body_size 10M`). Увеличивайте оба значения согласованно.

### Мало RAM на сервере
Если процесс падает по памяти:
- уменьшите `--workers` до `1` в `deploy/systemd/fashion-mnist.service`;
- добавьте swap (2 GB).

---

## API

### Health check

```http
GET /api/health
```

Ответ:
```json
{"ok": true, "model": "fashion_mnist_cnn.pth", "model_loaded": true}
```

### Предсказание

```http
POST /api/predict
Content-Type: multipart/form-data
field: image
```

Пример (Linux):
```bash
curl -X POST -F "image=@/path/to/photo.jpg" https://fastionlens.vorune.shop/api/predict
```

Пример (Windows PowerShell):
```powershell
curl.exe -X POST -F "image=@C:\path\to\photo.jpg" https://fastionlens.vorune.shop/api/predict
```
