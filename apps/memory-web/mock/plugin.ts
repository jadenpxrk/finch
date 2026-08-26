import type { IncomingMessage, ServerResponse } from "node:http";
import type { Plugin } from "vite";
import { handleMockRequest } from "./server.ts";

function memoryMockMiddleware(
  req: IncomingMessage,
  res: ServerResponse,
  next: () => void,
) {
  const url = req.url ?? "/";
  if (!url.startsWith("/api/")) {
    next();
    return;
  }
  void handleMockRequest(req, res).catch((error: unknown) => {
    if (res.headersSent) {
      res.end();
      return;
    }
    const message = error instanceof Error ? error.message : "mock error";
    res.statusCode = 500;
    res.setHeader("Content-Type", "application/json");
    res.end(JSON.stringify({ error: message }));
  });
}

export function memoryMockPlugin(): Plugin {
  return {
    name: "finch-memory-mock",
    configureServer(server) {
      server.middlewares.use(memoryMockMiddleware);
    },
  };
}
