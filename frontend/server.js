const http = require("node:http");
const fs = require("node:fs/promises");
const path = require("node:path");
const { URL } = require("node:url");

const CONFIG = {
  host: process.env.HOST || "127.0.0.1",
  port: Number.isNaN(Number.parseInt(process.env.PORT || "5174", 10))
    ? 5174
    : Number.parseInt(process.env.PORT || "5174", 10),
  publicUrl: process.env.PUBLIC_URL || "",
  apiBaseUrl: process.env.API_BASE_URL || "http://127.0.0.1:9001/api/v1",
};

const rootDir = __dirname;
const indexFile = path.join(rootDir, "index.html");

const MIME_TYPES = {
  ".css": "text/css; charset=utf-8",
  ".gif": "image/gif",
  ".htm": "text/html; charset=utf-8",
  ".html": "text/html; charset=utf-8",
  ".ico": "image/x-icon",
  ".jpeg": "image/jpeg",
  ".jpg": "image/jpeg",
  ".js": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".map": "application/json; charset=utf-8",
  ".png": "image/png",
  ".svg": "image/svg+xml; charset=utf-8",
  ".txt": "text/plain; charset=utf-8",
  ".webp": "image/webp",
  ".woff": "font/woff",
  ".woff2": "font/woff2",
};

function logStartup() {
  const serverUrl = CONFIG.publicUrl || `http://${CONFIG.host}:${CONFIG.port}`;
  console.log(`Frontend server running at ${serverUrl}`);
  console.log(`Serving static files from ${rootDir}`);
  console.log(`API base URL: ${CONFIG.apiBaseUrl}`);
  console.log("Config overrides: HOST, PORT, PUBLIC_URL, API_BASE_URL");
}

function safeResolve(requestPath) {
  const urlPath = decodeURIComponent(requestPath).replace(/^\/+/, "");
  const resolved = path.resolve(rootDir, urlPath);
  const relative = path.relative(rootDir, resolved);

  if (relative.startsWith("..") || path.isAbsolute(relative)) {
    return null;
  }

  return resolved;
}

async function readFileSafe(filePath, encoding = null) {
  try {
    return await fs.readFile(filePath, encoding ? { encoding } : undefined);
  } catch (error) {
    if (error && error.code === "ENOENT") {
      return null;
    }
    throw error;
  }
}

function getContentType(filePath) {
  return MIME_TYPES[path.extname(filePath).toLowerCase()] || "application/octet-stream";
}

async function renderIndexHtml() {
  const html = await readFileSafe(indexFile, "utf8");
  if (!html) {
    return null;
  }

  return html.replace(
    "</head>",
    `<script>window.__APP_CONFIG__ = { apiBaseUrl: ${JSON.stringify(CONFIG.apiBaseUrl)} };</script>\n  </head>`
  );
}

const server = http.createServer(async (req, res) => {
  try {
    const requestUrl = new URL(req.url || "/", `http://${req.headers.host || CONFIG.host}`);
    let filePath = safeResolve(requestUrl.pathname);

    if (!filePath) {
      res.writeHead(400, { "Content-Type": "text/plain; charset=utf-8" });
      res.end("Bad request");
      return;
    }

    if (requestUrl.pathname === "/" || requestUrl.pathname === "") {
      const html = await renderIndexHtml();
      if (!html) {
        res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
        res.end("Not found");
        return;
      }

      res.writeHead(200, {
        "Content-Type": "text/html; charset=utf-8",
        "Cache-Control": "no-cache",
      });
      res.end(html);
      return;
    }

    const fileBuffer = await readFileSafe(filePath);

    if (!fileBuffer) {
      res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
      res.end("Not found");
      return;
    }

    res.writeHead(200, {
      "Content-Type": getContentType(filePath),
      "Cache-Control": "no-cache",
    });
    res.end(fileBuffer);
  } catch (error) {
    res.writeHead(500, { "Content-Type": "text/plain; charset=utf-8" });
    res.end(`Internal server error: ${error.message}`);
  }
});

server.listen(CONFIG.port, CONFIG.host, logStartup);
