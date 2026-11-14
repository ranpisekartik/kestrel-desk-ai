---
title: Setting Up Work Email on Your Phone
domain: it
owner: IT Service Desk
last_updated: 2026-04-18
---

# Setting Up Work Email on Your Phone

## Which app to use

Kestrel Cloud email, calendar and contacts run on **Microsoft 365**. On phones and tablets, you must use the **Microsoft Outlook** app.

The built-in mail apps, such as **Apple Mail** on iPhone and **Gmail** or **Samsung Email** on Android, are **blocked** and will not sync your work email. This is because Outlook lets us protect company data on your phone without managing the rest of it.

Your phone must:

- run **iOS 17 or later**, or **Android 12 or later**;
- have a screen lock (PIN, fingerprint or face unlock);
- not be jailbroken or rooted.

## What the company can and cannot see

To protect company data, Outlook uses an **app protection policy** through Microsoft Intune. This applies **only to work apps**, not to your whole phone.

| The company **can** | The company **cannot** |
|---|---|
| Require a PIN to open Outlook | See your personal photos, messages or apps |
| Stop you copying work email into personal apps | See your location or browsing history |
| Erase work email from the Outlook app if your phone is lost or you leave | Erase your personal data or reset your phone |

## Set up email on iPhone

1. Install **Microsoft Outlook** and **Microsoft Authenticator** from the App Store. Authenticator is needed in the background for the app protection policy; you don't need to open it.
2. Open Outlook and tap **Add account**.
3. Enter your Kestrel Cloud email address and tap **Continue**.
4. Sign in with your Kestrel Cloud password and approve the **Okta Verify** prompt.
5. When Outlook says **"Your organisation is now protecting its data in this app"**, tap **OK** and restart Outlook.
6. Set a 6-digit Outlook PIN when asked.

Your email, calendar and contacts appear within a few minutes.

## Set up email on Android

1. Install **Microsoft Outlook** and **Intune Company Portal** from Google Play. Company Portal is needed in the background for the app protection policy; you don't need to sign in to it.
2. Open Outlook and tap **Add account**.
3. Enter your Kestrel Cloud email address and tap **Continue**.
4. Sign in with your Kestrel Cloud password and approve the **Okta Verify** prompt.
5. When Outlook asks you to apply your organisation's policy, tap **OK** and restart Outlook.
6. Set a 6-digit Outlook PIN when asked.

## Common problems

| Problem | Fix |
|---|---|
| Outlook keeps asking for your password | Your password was changed recently. In Outlook, go to **Settings → your account → Delete account**, then add it again with the new password. |
| "Your device doesn't meet your organisation's requirements" | Update your phone to the minimum OS version (iOS 17 or Android 12) and set a screen lock. |
| "App protection setup failed" on Android | Install Intune Company Portal from Google Play, then remove and re-add the account in Outlook. |
| Email works but the calendar is empty | In Outlook, go to **Settings → your account → Reset account**. |
| You can't paste text from a work email into WhatsApp | This is expected. Copying work data into personal apps is blocked. |

If none of these help, raise a request on the IT Service Portal under **Email & Calendar**, or call the IT Service Desk at **ext. 2020**.

## When you leave or lose your phone

- **Lost phone:** report it to the IT Service Desk at **ext. 2020** straight away. IT will erase work email from the Outlook app remotely. Your personal data is not touched. If Okta Verify was on the same phone, follow the *Lost or stolen phone* steps in the MFA guide.
- **New phone:** set up Outlook on the new phone using the steps above, then delete the Outlook app from the old phone.
- **Leaving Kestrel Cloud:** work email is erased from your phone's Outlook app automatically on your last working day.

## FAQ

**Can I use the iPhone Mail app for work email?**
No. Only the Microsoft Outlook app can access Kestrel Cloud email on phones and tablets.

**Will IT be able to see my personal photos or messages?**
No. The company can only manage work data inside Outlook. It cannot see or erase anything else on your phone.

**How many phones can I set up work email on?**
Up to 3 phones or tablets.
