---
title: VPN Setup and Troubleshooting
domain: it
owner: IT Service Desk
last_updated: 2026-07-20
---

# VPN Setup and Troubleshooting

## What the VPN is for

Kestrel Cloud uses **GlobalProtect** as its VPN client. The VPN creates a secure connection from your laptop to the company network when you are not in the office.

You **need** the VPN to reach:

- internal engineering tools, such as our Git server, build servers and staging environments;
- production dashboards and admin consoles;
- finance and legal file shares.

You **do not** need the VPN for email, Slack, Microsoft Teams, KestrelHub, the IT Service Portal or the Password Portal. These work over the internet with single sign-on (SSO).

In the office, you are already on the corporate network (the `Kestrel-Corp` Wi-Fi or a wired port), so you do not need to connect to the VPN.

## Install the VPN on Windows

GlobalProtect is installed automatically on every company Windows laptop. If it is missing:

1. Open **Kestrel Software Center** from the Start menu.
2. Search for **GlobalProtect** and click **Install**. You do not need admin rights.
3. Restart your laptop when prompted.
4. Click the GlobalProtect globe icon in the system tray (bottom right of the screen).
5. Enter the portal address **vpn.kestrelcloud.com** and click **Connect**.
6. Sign in with your Kestrel Cloud email and password, then approve the **Okta Verify** prompt on your phone.

When the globe icon shows a shield, you are connected.

## Install the VPN on Mac

1. Open **Self Service** from your Applications folder.
2. Search for **GlobalProtect** and click **Install**.
3. When macOS asks, open **System Settings → Privacy & Security** and click **Allow** for the Palo Alto Networks system extension. The VPN will not connect until you do this.
4. Click the GlobalProtect globe icon in the menu bar (top right of the screen).
5. Enter the portal address **vpn.kestrelcloud.com** and click **Connect**.
6. Sign in with your Kestrel Cloud email and password, then approve the **Okta Verify** prompt.

The VPN can only be installed on **company-managed laptops**. It will not connect from personal computers, phones or tablets.

## Using the VPN day to day

- **Always-on for engineering:** laptops for engineers with production access connect automatically when they start up outside the office.
- **Session length:** the VPN disconnects after **12 hours** and asks you to sign in again.
- **Idle timeout:** you are disconnected after **2 hours** with no network activity.
- **Video calls:** Microsoft Teams and Zoom traffic goes directly to the internet, not through the VPN (split tunnelling), so calls stay smooth even when the VPN is connected.

## Common VPN errors and fixes

| Message or symptom | What it means | What to do |
|---|---|---|
| "Authentication failed" | Wrong password, or the Okta Verify prompt was not approved in time | Re-enter your password and approve the prompt within 60 seconds. If your password recently changed, use the new one. |
| "Portal does not exist" or "Gateway not found" | The portal address was typed incorrectly | Enter exactly `vpn.kestrelcloud.com`, with no `https://`. |
| Stuck on "Connecting…" for over a minute | Your home network or a hotel/café Wi-Fi is blocking the VPN | Restart your router or switch to your phone hotspot, then try again. |
| "Device is not compliant" | Your laptop is missing security updates or disk encryption is off | Install pending OS updates, restart, then connect again. |
| Connected, but internal sites don't load | DNS cache problem | Disconnect, wait 10 seconds and reconnect. On Windows you can also run `ipconfig /flushdns`. |
| Mac: VPN never connects after install | The system extension was not allowed | Go to **System Settings → Privacy & Security** and click **Allow**. |

If none of these help, raise a request on the IT Service Portal (https://servicedesk.kestrelcloud.com) under **Network & VPN**, or call the IT Service Desk at **ext. 2020**. Include a screenshot of the error and the time it happened.

## FAQ

**Do I need the VPN to check my email from home?**
No. Email, Slack, Microsoft Teams and KestrelHub work without the VPN.

**Can I use the VPN on my personal laptop?**
No. The VPN only connects from company-managed laptops.

**Why does the VPN disconnect every evening?**
VPN sessions last 12 hours, and you are also disconnected after 2 hours with no activity. Sign in again to reconnect.
