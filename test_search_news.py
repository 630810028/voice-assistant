import sys, os
sys.path.insert(0, 'D:/cc test')
from tools import _search_news

query = '2026年高考语文作文题目'
print('Testing _search_news with query:', query)
print('=' * 60)
result = _search_news(query)
print(result)
print('=' * 60)
if '未找到' in result:
    print('❌ Still not found!')
else:
    print('✅ Found results!')
