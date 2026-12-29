ip link

sudo ip link set wlan0 up

sudo nano /etc/wpa_supplicant/wpa_supplicant-wlan0.conf

ctrl_interface=DIR=/run/wpa_supplicant GROUP=netdev
update_config=1
country=US

# wpa_passphrase 'ssid' 'password'
network={
    ssid="Your_SSID"
    psk="Your_Password"
}


sudo nano /etc/systemd/network/25-wlan.network

[Match]
Name=wlan0
Type=wlan

[Network]
DHCP=yes


# Enable and start the network daemon
sudo systemctl enable --now systemd-networkd

# Enable and start the Wi-Fi credential parser mapped to wlan0
sudo systemctl enable --now wpa_supplicant@wlan0.service
ip addr show wlan0
ping -c 3 1.1.1.1

sudo apt update
sudo apt install network-manager

sudo systemctl stop systemd-networkd
sudo systemctl disable systemd-networkd
sudo systemctl stop wpa_supplicant@wlan0.service
sudo systemctl disable wpa_supplicant@wlan0.service

sudo systemctl enable --now NetworkManager.service

sudo nmcli device set wlan0 managed yes
nmcli device wifi list
sudo nmcli device wifi connect "Your_SSID" --ask
nmcli connection show
ping -c 3 google.com

sudo nano /etc/NetworkManager/NetworkManager.conf
[main]
plugins=ifupdown,keyfile

[ifupdown]
managed=true

sudo nano /etc/network/interfaces
auto lo
iface lo inet loopback

sudo rm /etc/systemd/network/25-wlan.network
sudo systemctl restart NetworkManager.service

# programmatically set password
echo "802-11-wireless-security.psk:Your_Actual_Password" > /tmp/wifi_secret
chmod 600 /tmp/wifi_secret
sudo nmcli --passwd-file /tmp/wifi_secret device wifi connect "Your_SSID"
rm /tmp/wifi_secret