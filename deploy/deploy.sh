#!/usr/bin/env bash
# Deploy/setup script for Ubuntu/Debian server.
# Domain: fastionlens.vorune.shop
# Run as a sudo-capable user from the project directory (/opt/fashion-mnist).
set -euo pipefail

DOMAIN="fastionlens.vorune.shop"
APP_DIR="/opt/fashion-mnist"
SERVICE_NAME="fashion-mnist"

sudo apt update
sudo apt install -y python3 python3-venv python3-pip nginx certbot python3-certbot-nginx ufw

sudo ufw allow OpenSSH
sudo ufw allow 'Nginx Full'
sudo ufw --force enable

cd ""
python3 -m venv venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install -r requirements.txt
./venv/bin/pip install gunicorn

sudo mkdir -p /var/log/fashion-mnist
sudo chown -R "":"" /var/log/fashion-mnist

sudo cp deploy/systemd/fashion-mnist.service /etc/systemd/system/.service
sudo sed -i "s/^User=.*/User=/" /etc/systemd/system/.service
sudo sed -i "s/^Group=.*/Group=/" /etc/systemd/system/.service
sudo systemctl daemon-reload
sudo systemctl enable --now 

sudo cp deploy/nginx/.http.conf /etc/nginx/sites-available/
sudo ln -sf /etc/nginx/sites-available/ /etc/nginx/sites-enabled/
sudo nginx -t
sudo systemctl reload nginx

# Issue Let's Encrypt certificate and configure HTTPS redirect
sudo certbot --nginx -d ""

sudo systemctl restart 
sudo certbot renew --dry-run

echo "Deployed: https://"
