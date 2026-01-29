#!/bin/bash

# Stop on error
set -e

echo "🚀 Starting DigitalOcean Deployment for cyber-iot.tech..."

# 1. Update System & Install Dependencies
echo "📦 Installing System Dependencies (Python, Nginx, MongoDB)..."
sudo apt-get update
sudo apt-get install -y python3-venv python3-pip nginx gnupg curl

# Install MongoDB (Community Edition 7.0 for Ubuntu 22.04/24.04)
if ! command -v mongod &> /dev/null; then
    curl -fsSL https://www.mongodb.org/static/pgp/server-7.0.asc | \
       sudo gpg -o /usr/share/keyrings/mongodb-server-7.0.gpg \
       --dearmor
    echo "deb [ arch=amd64,arm64 signed-by=/usr/share/keyrings/mongodb-server-7.0.gpg ] https://repo.mongodb.org/apt/ubuntu jammy/mongodb-org/7.0 multiverse" | sudo tee /etc/apt/sources.list.d/mongodb-org-7.0.list
    sudo apt-get update
    sudo apt-get install -y mongodb-org
    sudo systemctl start mongod
    sudo systemctl enable mongod
fi

# 2. Setup Project Directory
PROJECT_DIR="/var/www/industrial-security-gnn-rl"
echo "📂 Setting up project in $PROJECT_DIR..."

# Create directory if not exists (User should upload files here first)
if [ ! -d "$PROJECT_DIR" ]; then
    echo "❌ Error: Project files not found in $PROJECT_DIR. Please upload them first."
    exit 1
fi

cd $PROJECT_DIR

# 3. Setup Python Environment
echo "🐍 Creating Virtual Environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
fi

echo "📦 Installing Python Requirements..."
./venv/bin/pip install --upgrade pip
./venv/bin/pip install -r requirements.txt
# Force install PyTorch CPU version for server (lighter)
./venv/bin/pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# 4. Initialize Database
echo "💽 Syncing Topology to MongoDB..."
PYTHONPATH=. ./venv/bin/python3 src/utils/db_sync.py

# 5. Configure Nginx
echo "🌐 Configuring Nginx Reverse Proxy..."
sudo cp deployment/nginx.conf /etc/nginx/sites-available/cyber-iot.tech
sudo ln -sf /etc/nginx/sites-available/cyber-iot.tech /etc/nginx/sites-enabled/
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t
sudo systemctl restart nginx

# 6. Setup Systemd Service
echo "⚙️  Installing Systemd Service..."
sudo cp deployment/swat_dashboard.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable swat_dashboard
sudo systemctl restart swat_dashboard

# 7. Setup SSL (HTTPS)
echo "🔒 Requesting SSL Certificate (Let's Encrypt)..."
sudo apt-get install -y certbot python3-certbot-nginx
# Note: User must run this interactively or we assume -n if email provided
# sudo certbot --nginx -d cyber-iot.tech -d www.cyber-iot.tech

echo "✅ Deployment Complete! Visit http://cyber-iot.tech"
