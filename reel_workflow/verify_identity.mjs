import { getIdentity } from "../cursor/identity.js";

const chunks = [];
for await (const chunk of process.stdin) chunks.push(chunk);
const headers = JSON.parse(Buffer.concat(chunks).toString("utf8") || "{}");
const identity = await getIdentity({ headers });

if (!identity.verified) {
  process.stdout.write(JSON.stringify({ verified: false, reason: identity.reason || "unverified" }));
  process.exit(0);
}

process.stdout.write(
  JSON.stringify({
    verified: true,
    sub: identity.sub,
    kind: identity.kind,
  }),
);
