/**
 * Validates that a single-file MCP workbench HTML document is structurally
 * complete and contains a real #root mount container inside <body> BEFORE the
 * inline entry <script>. Literals inside <style> or <script> cannot spoof the
 * mount node because only the pre-script <body> segment is inspected.
 */
export function validateWorkbenchHtml(text: string): string | null {
  if (!text || text.trim().length === 0) {
    return "MCP 工作台 HTML 为空（0 字节），拒绝缓存并返回";
  }
  if (!/^\s*<!doctype\s+html>/i.test(text) || !/<html[\s>]/i.test(text)) {
    return "MCP 工作台 HTML 缺少文档头或 <html> 标签";
  }

  const headCloseMatch = /<\/head>/i.exec(text);
  if (!headCloseMatch) {
    return "MCP 工作台 HTML 缺少闭合 </head> 标签";
  }
  const afterHeadIndex = headCloseMatch.index + headCloseMatch[0].length;
  const afterHead = text.slice(afterHeadIndex);

  const bodyOpenMatch = /<body\b[^>]*>/i.exec(afterHead);
  if (!bodyOpenMatch) {
    return "MCP 工作台 HTML 缺少 <body> 起始标签";
  }
  const bodyContentStart =
    afterHeadIndex + bodyOpenMatch.index + bodyOpenMatch[0].length;

  const afterBodyOpen = text.slice(bodyContentStart);
  const scriptOpenMatch = /<script\b[^>]*>/i.exec(afterBodyOpen);
  if (!scriptOpenMatch) {
    return "MCP 工作台 HTML 缺少 <body> 内的入口 <script> 标签";
  }
  const scriptStart = bodyContentStart + scriptOpenMatch.index;

  // Strictly inspect ONLY the real <body> segment prior to the first <script>
  // (with HTML comments stripped) so string literals inside inline scripts can
  // never spoof a missing mount container.
  const preScriptBody = text
    .slice(bodyContentStart, scriptStart)
    .replace(/<!--[\s\S]*?-->/g, "");
  if (
    !/<div\b[^>]*\bid=(?:"root"|'root'|root(?=[\s>]))[^>]*>\s*<\/div>/i.test(
      preScriptBody,
    )
  ) {
    return "MCP 工作台 HTML 的 <body> 中缺少真实 #root 挂载容器";
  }

  const lastScriptClose = text.toLowerCase().lastIndexOf("</script>");
  if (lastScriptClose <= scriptStart) {
    return "MCP 工作台 HTML 脚本块缺少闭合 </script> 标签";
  }

  const trailing = text.slice(lastScriptClose + "</script>".length);
  if (!/^\s*<\/body>\s*<\/html>\s*$/i.test(trailing)) {
    return "MCP 工作台 HTML 缺少闭合 </body></html>，文件可能被截断";
  }

  return null;
}
