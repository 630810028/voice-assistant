"""Test Bing fallback search for Chinese content."""
import urllib.request, re, html as html_mod
from urllib.parse import quote

query = "2026年高考语文作文题目"
_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"

url = "https://www.bing.com/search?q=" + quote(query) + "&setlang=zh-cn&cc=cn"
print(f"Fetching: {url[:80]}...")
req = urllib.request.Request(url, headers={
    "User-Agent": _UA,
    "Accept-Language": "zh-CN,zh;q=0.9",
})
with urllib.request.urlopen(req, timeout=10) as resp:
    html = resp.read().decode("utf-8", errors="replace")

print(f"HTML length: {len(html)}")

# Try multiple patterns
patterns = {
    "b_algo": r'<li[^>]*class="b_algo"[^>]*>(.*?)</li>',
    "b_algo2": r'<li[^>]*class="[^"]*b_algo[^"]*"[^>]*>(.*?)</li>',
}

for name, pat in patterns.items():
    blocks = re.findall(pat, html, re.DOTALL)
    print(f"\nPattern '{name}': {len(blocks)} blocks")
    if blocks:
        for i, b in enumerate(blocks[:3]):
            print(f"\n--- Result {i+1} (len={len(b)}) ---")
            # Extract title
            tm = re.search(r'<h2[^>]*>.*?<a[^>]*href="([^"]*)"[^>]*>(.*?)</a>', b, re.DOTALL)
            if tm:
                title = re.sub(r'<[^>]+>', "", tm.group(2)).strip()
                print(f"  URL: {tm.group(1)[:80]}")
                print(f"  Title: {title[:100]}")
            # Extract snippet
            sm = re.search(r'<p[^>]*>(.*?)</p>', b, re.DOTALL)
            if sm:
                snippet = re.sub(r'<[^>]+>', "", sm.group(1)).strip()
                print(f"  Snippet: {html_mod.unescape(snippet)[:150]}")

# Also save the raw HTML structure around search results
with open("D:/cc test/bing_debug.html", "w", encoding="utf-8") as f:
    f.write(html)
print("\n[Saved full HTML to bing_debug.html]")

