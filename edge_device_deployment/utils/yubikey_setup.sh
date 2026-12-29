sudo apt update && sudo apt install -y libpam-u2f pamu2fcfg

sudo mkdir -p /etc/Yubico
pamu2fcfg -N -u sentinel -o pam://rpi5b -i pam://rpi5b | sudo tee /etc/Yubico/u2f_mappings >/dev/null
sudo chmod 0644 /etc/Yubico/u2f_mappings

# sudo python3 - <<'EOF'
# with open("/etc/Yubico/u2f_mappings", "r") as f:
#     text = f.read()
# marker = "+presence"
# idx = text.find(marker)
# if idx != -1:
#     cleaned = text[: idx + len(marker)] + "\n"
#     with open("/etc/Yubico/u2f_mappings", "w") as f:
#         f.write(cleaned)
# EOF
# sudo chmod 0644 /etc/Yubico/u2f_mappings

auth sufficient pam_u2f.so authfile=/etc/Yubico/u2f_mappings origin=pam://rpi5b appid=pam://rpi5b cue
sudo sed -i 's|^auth sufficient pam_u2f\.so .*|auth sufficient pam_u2f.so authfile=/etc/Yubico/u2f_mappings origin=pam://rpi5b appid=pam://rpi5b cue pinverification=1|' /etc/pam.d/common-auth