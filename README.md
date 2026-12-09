# Веб-сервис классификации одежды (Fashion-MNIST)

Учебный проект по машинному обучению: свёрточная нейронная сеть (CNN) классифицирует изображение одежды по 10 категориям, а Flask-сервис предоставляет удобный веб-интерфейс и HTTP API для загрузки изображения и просмотра результата.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN-EE4C2C?style=flat-square)
![Flask](https://img.shields.io/badge/Flask-web%20service-000000?style=flat-square)
![Gunicorn](https://img.shields.io/badge/Gunicorn-WSGI-499848?style=flat-square)
![Nginx](https://img.shields.io/badge/Nginx-reverse%20proxy-009639?style=flat-square)

## Возможности

- загрузка изображения через drag-and-drop, выбор файла или вставку из буфера;
- приведение картинки к формату Fashion-MNIST: grayscale 28×28, тёмный фон, объект по центру;
- отображение предсказанного класса, уверенности модели и топ-3 вариантов;
- показ вероятностей по всем 10 классам;
- визуализация того, что именно «увидела» модель после предобработки;
- 10 готовых примеров из тестовой выборки;
- HTTP API `/api/predict` и проверка состояния `/api/health`.

## Классы

| № | Класс | № | Класс |
|---|-------|---|-------|
| 0 | Футболка / топ | 5 | Сандалии |
| 1 | Брюки | 6 | Рубашка |
| 2 | Пуловер | 7 | Кроссовок |
| 3 | Платье | 8 | Сумка |
| 4 | Пальто | 9 | Ботинок |

## Структура проекта

```text
Fashion_MNIST_Web_Service/
├── app.py                     # Flask-приложение и API
├── train.py                   # Обучение и оценка CNN
├── requirements.txt           # Python-зависимости
├── run.bat                    # Локальный запуск в Windows
├── src/
│   ├── model.py               # Архитектура FashionCNN
│   ├── preprocessing.py       # Подготовка пользовательских изображений
│   └── inference.py           # Загрузка весов и предсказание
├── templates/index.html       # Веб-интерфейс
├── static/
│   ├── css/style.css
│   ├── js/app.js
│   └── samples/               # Примеры из тестовой выборки
├── models/
│   ├── fashion_mnist_cnn.pth  # Обученная модель
│   ├── metrics.json
│   └── classes.json
├── tests/                     # unittest-тесты
├── notebooks/                 # Ноутбук с обучением
├── docs/                      # Графики, матрица ошибок, отчёт
└── data/                      # Датасет (скачивается автоматически)
```

## Локальный запуск (Windows)

Модель уже обучена и лежит в `models/fashion_mnist_cnn.pth`, поэтому для запуска сервиса дообучение не требуется.

```powershell
cd C:\Users\user\Desktop\Fashion_MNIST_Web_Service
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Сервис будет доступен по адресу: <http://127.0.0.1:5000>

Остановка: `Ctrl+C`.

> PyTorch устанавливается как CPU-версия. Для обучения на GPU установите CUDA-сборку PyTorch с официального сайта PyTorch, после чего `train.py` автоматически выберет `cuda`.

## Переобучение модели (опционально)

Датасет Fashion-MNIST скачивается автоматически в папку `data/` (около 30 МБ).

```powershell
python train.py
```

Параметры обучения:

```powershell
python train.py --epochs 8 --batch-size 64 --lr 0.001 --augment
```

После обучения обновляются:

- `models/fashion_mnist_cnn.pth` — веса модели;
- `models/metrics.json` — accuracy, loss, матрица ошибок, время обучения;
- `models/classes.json` — названия классов;
- `docs/training_history.png` — графики accuracy и loss;
- `docs/confusion_matrix.png` — матрица ошибок;
- `docs/prediction_examples.png` — примеры предсказаний;
- `static/samples/*.png` — примеры для веб-интерфейса.

---

## Полный деплой на сервер (Ubuntu/Debian) с доменом и HTTPS

Ниже — production-развёртывание на VPS с Ubuntu 22.04/24.04: приложение работает под `gunicorn`, наружу отдаётся через `Nginx`, домен привязан по DNS, SSL-сертификат выпускается через Let's Encrypt (`certbot`) и продлевается автоматически.

### Что понадобится

- VPS/сервер с Ubuntu 22.04 или 24.04 (минимум 1 vCPU, 2 ГБ RAM, 10 ГБ диск).
- Домен (например, `fashion.example.com`), которым вы управляете.
- Доступ к серверу по SSH под пользователем с `sudo`.
- Открытые порты `22` (SSH), `80` (HTTP), `443` (HTTPS).

> В командах ниже замените `fashion.example.com` на ваш домен, а `deploy` — на имя вашего пользователя на сервере (можно использовать и текущего пользователя).

### 1. Подключение к серверу

```bash
ssh deploy@<IP_СЕРВЕРА>
```

Обновите систему:

```bash
sudo apt update && sudo apt upgrade -y
```

### 2. Настройка DNS (домен)

В панели управления доменом/DNS создайте A-запись:

| Тип | Имя (хост) | Значение | TTL |
|-----|------------|----------|-----|
| A | `fashion` (или `@` для корневого домена) | `<IP_ВАШЕГО_СЕРВЕРА>` | 300 |

Проверка (с вашего ПК или с сервера):

```bash
ping fashion.example.com
```

Домен должен резолвиться в IP вашего сервера. До выпуска SSL-сертификата DNS уже должен указывать на сервер.

### 3. Установка системных зависимостей

```bash
sudo apt install -y python3 python3-venv python3-pip git nginx certbot python3-certbot-nginx ufw
```

### 4. Настройка firewall (UFW)

```bash
sudo ufw allow OpenSSH
sudo ufw allow 'Nginx Full'
sudo ufw --force enable
sudo ufw status
```

Должны быть разрешены `OpenSSH` и `Nginx Full` (порты 80, 443).

### 5. Загрузка проекта на сервер

Вариант А — через `git` (если проект в репозитории):

```bash
sudo mkdir -p /opt/fashion-mnist
sudo chown -R $USER:$USER /opt/fashion-mnist
git clone <URL_ВАШЕГО_РЕПОЗИТОРИЯ> /opt/fashion-mnist
cd /opt/fashion-mnist
```

Вариант Б — копирование архива/папки с локальной машины (PowerShell на вашем ПК):

```powershell
scp -r C:\Users\user\Desktop\Fashion_MNIST_Web_Service deploy@<IP_СЕРВЕРА>:/opt/fashion-mnist
```

После копирования на сервере:

```bash
cd /opt/fashion-mnist
ls
# должны быть видны app.py, requirements.txt, src/, models/, templates/, static/ ...
```

> Если `scp` скопировал вложенную папку `Fashion_MNIST_Web_Service`, перейдите в неё или перенесите содержимое на уровень выше, чтобы `app.py` лежал прямо в `/opt/fashion-mnist`.

### 6. Создание виртуального окружения и установка зависимостей

```bash
cd /opt/fashion-mnist
python3 -m venv venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install -r requirements.txt
./venv/bin/pip install gunicorn
```

Проверка, что приложение стартует:

```bash
cd /opt/fashion-mnist
./venv/bin/python -c "from app import app; print('ok')"
```

Пробный запуск (временно):

```bash
./venv/bin/gunicorn --bind 127.0.0.1:8000 --workers 2 --threads 2 --timeout 120 app:app
```

В другом терминале/сессии:

```bash
curl -s http://127.0.0.1:8000/api/health
```

Ожидаемый ответ: `{"model":"fashion_mnist_cnn.pth","model_loaded":false,"ok":true}` (или `model_loaded:true` после первого запроса). Остановите пробный запуск `Ctrl+C`.

### 7. Создание systemd-сервиса (автозапуск)

Создайте unit-файл:

```bash
sudo nano /etc/systemd/system/fashion-mnist.service
```

Вставьте содержимое (замените `User`/`Group` на вашего пользователя, если он отличается от `deploy`):

```ini
[Unit]
Description=Fashion MNIST Flask Web Service (Gunicorn)
After=network.target

[Service]
Type=simple
User=deploy
Group=deploy
WorkingDirectory=/opt/fashion-mnist
Environment="PATH=/opt/fashion-mnist/venv/bin"
Environment="HOST=127.0.0.1"
Environment="PORT=8000"
ExecStart=/opt/fashion-mnist/venv/bin/gunicorn \
    --workers 2 \
    --threads 2 \
    --timeout 120 \
    --bind 127.0.0.1:8000 \
    --access-logfile /var/log/fashion-mnist/access.log \
    --error-logfile /var/log/fashion-mnist/error.log \
    app:app
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

Создайте каталог для логов и выдайте права:

```bash
sudo mkdir -p /var/log/fashion-mnist
sudo chown -R deploy:deploy /var/log/fashion-mnist
```

Запустите и включите автозапуск:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now fashion-mnist
sudo systemctl status fashion-mnist
```

Статус должен быть `active (running)`. Проверка локально:

```bash
curl -s http://127.0.0.1:8000/api/health
```

Полезные команды:

```bash
sudo systemctl restart fashion-mnist   # перезапуск
sudo systemctl stop fashion-mnist      # остановка
sudo journalctl -u fashion-mnist -f     # логи в реальном времени
tail -f /var/log/fashion-mnist/error.log
```

### 8. Настройка Nginx (reverse proxy + домен)

Создайте конфиг сайта:

```bash
sudo nano /etc/nginx/sites-available/fashion-mnist
```

Вставьте (замените `fashion.example.com` на ваш домен):

```nginx
server {
    listen 80;
    listen [::]:80;
    server_name fashion.example.com;

    client_max_body_size 10M;

    access_log /var/log/nginx/fashion-mnist.access.log;
    error_log  /var/log/nginx/fashion-mnist.error.log;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 120s;
        proxy_connect_timeout 120s;
    }
}
```

Активируйте конфиг и проверьте:

```bash
sudo ln -s /etc/nginx/sites-available/fashion-mnist /etc/nginx/sites-enabled/fashion-mnist
sudo nginx -t
sudo systemctl reload nginx
```

Команда `nginx -t` должна показать `syntax is ok` и `test is successful`.

На этом этапе сайт должен открываться по HTTP: `http://fashion.example.com`.

Проверка:

```bash
curl -I http://fashion.example.com
```

### 9. Получение SSL-сертификата (Let's Encrypt) и включение HTTPS

Certbot автоматически получит сертификат и перепишет конфиг Nginx для HTTPS-редиректа.

```bash
sudo certbot --nginx -d fashion.example.com
```

Certbot задаст несколько вопросов:
- укажите e-mail (для уведомлений об истечении сертификата);
- согласитесь с условиями;
- выберите редирект HTTP → HTTPS (рекомендуется вариант `2` — Redirect).

Проверка:

```bash
sudo certbot certificates
```

После этого сайт будет доступен по адресу: **`https://fashion.example.com`**.

Проверка из терминала:

```bash
curl -I https://fashion.example.com
curl -s https://fashion.example.com/api/health
```

### 10. Автопродление сертификата

Certbot устанавливает systemd-timer/cron для автоматического продления. Проверка:

```bash
sudo systemctl status certbot.timer
sudo certbot renew --dry-run
```

Команда `--dry-run` должна завершиться успешно. Реальное продление происходит автоматически, когда до истечения сертификата остаётся меньше 30 дней (сертификат Let's Encrypt действует 90 дней).

### 11. Проверка после деплоя

Чек-лист:

- [ ] `https://fashion.example.com` открывается в браузере.
- [ ] HTTP `http://fashion.example.com` редиректит на HTTPS.
- [ ] Загрузка изображения и предсказание работают.
- [ ] `https://fashion.example.com/api/health` возвращает `{"ok": true, ...}`.
- [ ] `sudo systemctl status fashion-mnist` — `active (running)`.
- [ ] `sudo systemctl status nginx` — `active (running)`.
- [ ] `sudo certbot certificates` показывает валидный сертификат.

Быстрая проверка API с сервера:

```bash
curl -s https://fashion.example.com/api/health
```

---

## Обновление проекта на сервере

Когда нужно выкатить новую версию:

```bash
cd /opt/fashion-mnist
# если используете git:
git pull

# активируйте venv и обновите зависимости (если менялись)
./venv/bin/pip install -r requirements.txt

# перезапуск сервиса
sudo systemctl restart fashion-mnist
sudo systemctl status fashion-mnist
```

Если файлы копируются вручную с ПК:

```powershell
scp -r C:\Users\user\Desktop\Fashion_MNIST_Web_Service\* deploy@<IP_СЕРВЕРА>:/opt/fashion-mnist/
```

Затем на сервере:

```bash
sudo systemctl restart fashion-mnist
```

> Не перезаписывайте на сервере `venv/` и `data/` без необходимости. Папку `models/` перезаписывайте только если вы действительно обновили веса модели.

## Резервная копия

Минимально достаточно сохранить:

- `models/` (обученная модель и метрики);
- `app.py`, `src/`, `templates/`, `static/`, `requirements.txt` (код);
- `/etc/systemd/system/fashion-mnist.service` (конфиг сервиса);
- `/etc/nginx/sites-available/fashion-mnist` (конфиг Nginx).

Пример бэкапа на сервере:

```bash
mkdir -p ~/backups
tar -czf ~/backups/fashion-mnist-$(date +%F).tar.gz \
  -C /opt fashion-mnist \
  -C / etc/systemd/system/fashion-mnist.service \
  -C / etc/nginx/sites-available/fashion-mnist
```

## Устранение неполадок

**Сервис не запускается (`systemctl status fashion-mnist` показывает ошибку):**
```bash
sudo journalctl -u fashion-mnist -n 100 --no-pager
tail -n 100 /var/log/fashion-mnist/error.log
```
Частые причины: не установлен `gunicorn` в venv, неверный путь в `WorkingDirectory`, не хватает прав на `/var/log/fashion-mnist`.

**502 Bad Gateway от Nginx:**
- проверьте, что gunicorn запущен: `sudo systemctl status fashion-mnist`;
- проверьте, что он слушает нужный порт: `curl -s http://127.0.0.1:8000/api/health`;
- посмотрите лог Nginx: `sudo tail -n 100 /var/log/nginx/fashion-mnist.error.log`.

**Сертификат не выпускается (certbot):**
- домен должен указывать на IP сервера (`ping fashion.example.com`);
- порт 80 должен быть открыт снаружи (`sudo ufw status`);
- в `server_name` в Nginx должен быть указан ваш реальный домен;
- проверьте: `sudo nginx -t` и `sudo systemctl reload nginx`.

**Ошибка "файл слишком большой" при загрузке:**
- лимит приложения: 10 МБ (`MAX_CONTENT_LENGTH` в `app.py`);
- лимит Nginx: `client_max_body_size 10M;` в конфиге сайта — значения должны согласовываться.

**Модель не найдена / сервис отдаёт 503:**
- убедитесь, что файл существует: `ls -lh /opt/fashion-mnist/models/fashion_mnist_cnn.pth`;
- проверьте права: `ls -la /opt/fashion-mnist/models/`.

**Нехватка памяти на маленьком VPS (1 ГБ RAM):**
- уменьшите число воркеров gunicorn до `1` в unit-файле;
- добавьте swap:
  ```bash
  sudo fallocate -l 2G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
  ```

---

## Архитектура модели

Архитектура простой CNN по учебнику по MNIST, адаптированная под задачу:

```text
Вход: 28 × 28 × 1 (grayscale)
↓
Conv2D: 32 фильтра 3 × 3, padding='same', ReLU
↓
MaxPooling 2 × 2
↓
Conv2D: 64 фильтра 3 × 3, padding='same', ReLU
↓
MaxPooling 2 × 2
↓
Flatten: 7 × 7 × 64 = 3136
↓
Dense: 128 нейронов, ReLU
↓
Dense: 10 нейронов, Softmax
```

Число обучаемых параметров — **421 642**.

## Результаты

Фактические метрики после обучения:

| Метрика | Значение |
|---|---|
| Датасет | Fashion-MNIST |
| Размер обучающей выборки | 50 000 изображений |
| Валидация | 10 000 изображений |
| Тест | 10 000 изображений |
| Эпох | 5 |
| Best validation accuracy | 92.03% |
| **Test accuracy** | **91.39%** |
| Test loss | 0.2352 |
| Время обучения (CPU) | 223 с |
| Точность веб-инференса на 2000 изображениях | 91.80% |

Графики и матрица ошибок находятся в папке `docs/`.

## HTTP API

### Проверка состояния

```http
GET /api/health
```

```json
{"ok": true, "model": "fashion_mnist_cnn.pth", "model_loaded": true}
```

### Классификация изображения

```http
POST /api/predict
Content-Type: multipart/form-data
```

Поле формы: `image` — файл PNG/JPG/JPEG/WEBP/BMP до 10 МБ.

Пример ответа:

```json
{
  "ok": true,
  "class_id": 6,
  "label_ru": "Рубашка",
  "label_en": "Shirt",
  "emoji": "👕",
  "confidence": 0.9612,
  "top3": [
    {"class_id": 6, "label_ru": "Рубашка", "probability": 0.9612},
    {"class_id": 2, "label_ru": "Пуловер", "probability": 0.0201},
    {"class_id": 4, "label_ru": "Пальто", "probability": 0.0098}
  ],
  "processed_image": "data:image/png;base64,...",
  "preprocessing": {"inverted": false, "cropped": true},
  "inference_ms": 8.4,
  "device": "cpu"
}
```

Пример запроса из PowerShell:

```powershell
curl.exe -X POST -F "image=@C:\path\to\photo.jpg" https://fashion.example.com/api/predict
```

Пример запроса из Linux:

```bash
curl -X POST -F "image=@/path/to/photo.jpg" https://fashion.example.com/api/predict
```

## Тесты

```bash
python -m unittest discover -s tests -v
```

Проверяются архитектура модели, число параметров, предобработка светлых и тёмных изображений, граничные обращения, health-check и реальное предсказание через API.

## Как работает предобработка

1. Из изображения читается EXIF-ориентация, прозрачность накладывается на белый фон.
2. Изображение переводится в grayscale.
3. Если фон светлый, цвета инвертируются — как в Fashion-MNIST, где фон тёмный.
4. Оценивается и удаляется фон, находится ограничивающий прямоугольник объекта.
5. По маске сохраняется мягкий силуэт объекта и центрируется в квадрате с полями.
6. Силуэт уменьшается до размера, близкого к 28×28.
7. Значения переводятся в диапазон `[0, 1]` и подаются в CNN.

## Ограничения

Модель обучена на стандартизированных изображениях 28×28. Она лучше всего работает на предметах одежды с контрастным фоном. Сложные сцены, несколько предметов в кадре, сильные ракурсы и пёстрый фон могут снижать точность. Для промышленного применения нужна более крупная модель и аугментация.

## Используемые технологии

- Python 3.11+
- PyTorch, torchvision
- Flask, Gunicorn
- Nginx, Certbot / Let's Encrypt
- NumPy, Pillow, Matplotlib
- HTML, CSS, JavaScript для интерфейса клиента
