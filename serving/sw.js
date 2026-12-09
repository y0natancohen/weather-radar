"use strict";

self.addEventListener("push", event => {
  event.waitUntil(self.registration.showNotification("Your weather tag expired", {
    body: "What do you see now? Open the forecast to record a new observation.",
    tag: "weather-tag-expiry",
    icon: "/icon-192.png"
  }));
});

self.addEventListener("notificationclick", event => {
  event.notification.close();
  event.waitUntil((async () => {
    const pages = await self.clients.matchAll({type:"window", includeUncontrolled:true});
    const page = pages.find(client => new URL(client.url).pathname === "/");
    if (page) return page.focus();
    return self.clients.openWindow("/");
  })());
});
