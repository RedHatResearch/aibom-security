import { spawn } from "node:child_process";
import fs from "node:fs";

const serverDir = process.argv[2];
const allowedDir = process.argv[3];
const outFile = process.argv[4];

const child = spawn(process.execPath, [
  `${serverDir}/node_modules/@modelcontextprotocol/server-filesystem/dist/index.js`,
  allowedDir,
], {
  cwd: serverDir,
  env: { PATH: process.env.PATH, HOME: process.env.HOME, NODE_ENV: "production" },
  stdio: ["pipe", "pipe", "pipe"],
});

let buf = "";
const messages = [];
const stderr = [];
child.stderr.on("data", d => stderr.push(d.toString()));
child.stdout.on("data", d => {
  buf += d.toString();
  let i;
  while ((i = buf.indexOf("\n")) >= 0) {
    const line = buf.slice(0, i).trim();
    buf = buf.slice(i + 1);
    if (line) messages.push(JSON.parse(line));
  }
});

const send = obj => child.stdin.write(JSON.stringify(obj) + "\n");
const sleep = ms => new Promise(r => setTimeout(r, ms));

send({ jsonrpc: "2.0", id: 1, method: "initialize", params: {
  protocolVersion: "2025-06-18",
  capabilities: {},
  clientInfo: { name: "evidence-enumerator", version: "1.0.0" },
}});
await sleep(1500);
send({ jsonrpc: "2.0", method: "notifications/initialized" });
await sleep(300);
send({ jsonrpc: "2.0", id: 2, method: "tools/list", params: {} });
await sleep(2000);
send({ jsonrpc: "2.0", id: 3, method: "prompts/list", params: {} });
await sleep(500);
send({ jsonrpc: "2.0", id: 4, method: "resources/list", params: {} });
await sleep(1000);

const init = messages.find(m => m.id === 1);
const tools = messages.find(m => m.id === 2);
const prompts = messages.find(m => m.id === 3);
const resources = messages.find(m => m.id === 4);

const result = {
  method: "stdio JSON-RPC: initialize (2025-06-18), notifications/initialized, tools/list, prompts/list, resources/list",
  server: { command: "node", args: ["node_modules/@modelcontextprotocol/server-filesystem/dist/index.js", allowedDir] },
  initialize: init?.result ?? init?.error ?? null,
  tools_list: tools?.result ?? tools?.error ?? null,
  prompts_list: prompts?.result ?? prompts?.error ?? null,
  resources_list: resources?.result ?? resources?.error ?? null,
  stderr_lines: stderr.join("").split("\n").filter(Boolean),
  all_message_ids: messages.map(m => m.id ?? `notification:${m.method}`),
};
fs.writeFileSync(outFile, JSON.stringify(result, null, 2) + "\n");
console.log(JSON.stringify({
  tool_count: result.tools_list?.tools?.length ?? null,
  tool_names: result.tools_list?.tools?.map(t => t.name) ?? null,
  server_info: result.initialize?.serverInfo ?? null,
  stderr_lines: result.stderr_lines.length,
}, null, 2));
child.kill("SIGTERM");
setTimeout(() => process.exit(0), 300);
