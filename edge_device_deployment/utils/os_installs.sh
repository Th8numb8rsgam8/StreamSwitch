sudo apt install build-essential portaudio19-dev python3-dev
sudo apt install libmpv-dev
sudo apt install v4l-utils
sudo apt install -y libcairo2-dev libgirepository1.0-dev pkg-config
sudo apt install -y libdbus-1-dev libglib2.0-dev
sudo apt install python3-gi
sudo apt install pipx
pipx ensurepath

# reboot
pipx install uv
uv python install 3.11.13
# cd to main script
uv pip install -r  requirements.txt
uv run script.py

sudo apt update && sudo apt install -y \
  libportaudio2 \
  alsa-utils \
  libmpv2 \
  v4l-utils