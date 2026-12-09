import fs from "node:fs";
import path from "node:path";

const ALLOWED_FILES = new Set(["model.py", "train.py", "config.json"]);

function canonicalCwd(rawCwd?: string): string {
	const base = path.resolve(rawCwd || process.cwd());
	try {
		return fs.realpathSync(base);
	} catch {
		return base;
	}
}

export default function autoresearchGuard(pi: any) {
	pi.on("tool_call", (event: any, ctx: any) => {
		if (event?.toolName !== "edit" && event?.toolName !== "write") {
			return;
		}
		const rawPath = event?.input?.path;
		if (typeof rawPath !== "string" || rawPath.trim() === "") {
			return {
				block: true,
				reason: "Autoresearch guard: missing path for file write.",
			};
		}
		const cwd = canonicalCwd(ctx?.cwd);
		const resolved = path.resolve(cwd, rawPath);
		const rel = path.relative(cwd, resolved).split(path.sep).join("/");
		if (!ALLOWED_FILES.has(rel)) {
			return {
				block: true,
				reason: `Autoresearch guard: writes are restricted to model.py, train.py, and config.json (blocked: ${rel || rawPath})`,
			};
		}
	});
}
