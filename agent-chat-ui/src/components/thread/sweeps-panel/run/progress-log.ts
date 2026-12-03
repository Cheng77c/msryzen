/** Prepare log text for display without exposing local paths or call details. */
export function displayLog(log: string, hidden: string): string {
  return log
    .replace(/^[ \t]*at[ \t]+\S+[ \t]+\([^\r\n]*\)[ \t]*$/gm, hidden)
    .replace(/(?:[A-Za-z]:[\\/]|\\\\|\/|[^\s<>"'|\\/]+\\)[^\s<>"'|]*/g, hidden)
    .replace(/\b(?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*\([^()\r\n]*\)/g, hidden)
    .replace(/(\bline\s+\d+,\s+in\s+)[\w.<>]+/g, `$1${hidden}`);
}

export function logProgress(log: string): { tool: string; step: string; percent: string } | null {
  const lines = log.split(/[\r\n]+/).slice(-30).reverse();
  for (const line of lines) {
    const match = /(?:^|\s)([A-Za-z][\w.-]*)\s*\|\s*(.+?)\s*-\s*processing\s+(\d+(?:\.\d+)?)%/i.exec(line);
    if (match && Number(match[3]) <= 100) {
      return { tool: match[1], step: match[2].trim(), percent: `${match[3]}%` };
    }
  }
  return null;
}
