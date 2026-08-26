import {
  SidebarInset,
  SidebarProvider,
  SidebarTrigger,
  TooltipProvider,
  sx,
} from "@base-design-system/react";
import * as stylex from "@stylexjs/stylex";
import { Outlet, useRouterState } from "@tanstack/react-router";

import { AppSidebar } from "./AppSidebar";

const titles: Record<string, string> = {
  "/": "Ask",
  "/memory": "Memory",
  "/activity": "Activity",
};

const styles = stylex.create({
  inset: {
    minHeight: 0,
    height: "100svh",
    overflow: "hidden",
  },
  header: {
    display: "flex",
    alignItems: "center",
    gap: "0.5rem",
    paddingInline: "0.75rem",
    paddingBlock: "0.5rem",
  },
  title: {
    margin: 0,
    fontSize: "0.875rem",
    lineHeight: "1.25rem",
    fontWeight: "500",
  },
  main: {
    display: "flex",
    minHeight: 0,
    flex: "1 1 0%",
    flexDirection: "column",
  },
});

export function AppShell() {
  const pathname = useRouterState({ select: (state) => state.location.pathname });
  const title = titles[pathname] ?? "Finch";

  return (
    <TooltipProvider>
      <SidebarProvider>
        <AppSidebar />
        <SidebarInset sx={styles.inset}>
          <header {...sx(styles.header)}>
            <SidebarTrigger />
            <h1 {...sx(styles.title)}>{title}</h1>
          </header>
          <div {...sx(styles.main)}>
            <Outlet />
          </div>
        </SidebarInset>
      </SidebarProvider>
    </TooltipProvider>
  );
}
