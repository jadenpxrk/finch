import { createRootRoute, createRoute, createRouter } from "@tanstack/react-router";

import { AppShell } from "./layout/AppShell";
import { ActivityScreen } from "./screens/ActivityScreen";
import { AskScreen } from "./screens/AskScreen";
import { MemoryScreen } from "./screens/MemoryScreen";

const rootRoute = createRootRoute({
  component: AppShell,
});

const askRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/",
  component: AskScreen,
});

const memoryRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/memory",
  component: MemoryScreen,
});

const activityRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/activity",
  component: ActivityScreen,
});

const routeTree = rootRoute.addChildren([askRoute, memoryRoute, activityRoute]);

export const router = createRouter({ routeTree });

declare module "@tanstack/react-router" {
  interface Register {
    router: typeof router;
  }
}
