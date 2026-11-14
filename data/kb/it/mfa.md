---
title: Multi-Factor Authentication (MFA) Setup
domain: it
owner: IT Service Desk
last_updated: 2026-08-02
---

# Multi-Factor Authentication (MFA) Setup

## Why we use MFA

Multi-factor authentication (MFA) means you need two things to sign in: your **password** and a second check on a device you own. Even if someone steals your password, they cannot sign in without your second factor.

MFA is **mandatory for every employee and contractor** at Kestrel Cloud. It protects single sign-on (SSO), which covers email, Slack, KestrelHub, the VPN and all other internal systems.

## Approved MFA methods

| Method | Who uses it | Notes |
|---|---|---|
| **Okta Verify push notification** | Everyone (primary method) | Tap **Yes, it's me** on your phone. |
| **Okta Verify 6-digit code** | Everyone (backup) | Use when your phone has no internet. The code changes every 30 seconds. |
| **YubiKey security key** | Required for engineers with production access, Finance and People Operations | Touch the key when prompted. IT issues two keys: one for daily use and one spare. |

**SMS codes and phone calls are not allowed** as MFA methods, because SIM-swap attacks can intercept them.

## Set up Okta Verify (first time)

You set this up on your first day, during IT induction. To set it up yourself:

1. Install **Okta Verify** from the App Store (iPhone) or Google Play (Android). It is free.
2. On your laptop, go to **https://intranet.kestrelcloud.com** and sign in with your email and password.
3. When prompted to set up a second factor, choose **Okta Verify** and click **Set up**. A QR code appears.
4. In the Okta Verify app, tap **+ → Organization** and scan the QR code.
5. Allow notifications for Okta Verify when your phone asks. Without notifications, push prompts will not appear.
6. Complete the test prompt on your laptop.

Your phone must have a screen lock (PIN, fingerprint or face unlock). Okta Verify will refuse to set up on a phone without one.

## Moving to a new phone

Do this **before** you reset or hand in your old phone.

1. Install Okta Verify on the new phone.
2. On your laptop, go to **https://intranet.kestrelcloud.com → Profile → Security methods**.
3. Click **Set up another** next to Okta Verify and scan the QR code with the **new** phone.
4. Approve a test prompt on the new phone.
5. Click **Remove** next to the old phone's entry.

If you have already lost access to the old phone, follow the steps for a lost phone below.

## Lost or stolen phone

1. **Immediately** call the IT Service Desk at **ext. 2020**, or the IT on-call number **+91 80 4710 2020** out of hours. IT will remove the lost phone from your account so it cannot be used to approve sign-ins.
2. IT will verify your identity on a video call with your ID card.
3. IT will then give you a **temporary access code** that is valid for **24 hours**, so you can sign in while you set up Okta Verify on a replacement phone.

If the phone was a company phone, also report it on the IT Service Portal under **Lost or Stolen Device** so it can be wiped remotely.

## Unexpected MFA prompts

If you receive an Okta Verify prompt that you did not trigger, **tap "No, it's not me"**. Never approve a prompt just to make it stop. An unexpected prompt means someone may know your password. After denying it:

1. Change your password immediately at https://passwords.kestrelcloud.com.
2. Report it to the IT Service Desk at **ext. 2020**, who will check your account for suspicious sign-ins.

## FAQ

**Can I use Google Authenticator or Microsoft Authenticator instead of Okta Verify?**
No. Only Okta Verify and company-issued YubiKeys are approved.

**Can I get MFA codes by SMS?**
No. SMS is not an approved MFA method at Kestrel Cloud.

**How often will I be asked for MFA?**
On a company laptop, about once every 12 hours, and again whenever you connect to the VPN. On a new device or browser, every time you sign in.
