n = int(input())
input()  
shuffled = [input().strip() for _ in range(n)]
input()  # 'original'
original = [input().strip() for _ in range(n)]
original_blocks = set()
for i in range(n):
    for j in range(i+1, n+1):
        block = tuple(original[i:j])
        original_blocks.add(block)
dp = [float('inf')] * (n+1)
dp[0] = 0

for i in range(1, n+1):
    for j in range(i):
        if tuple(shuffled[j:i]) in original_blocks:
            if dp[j] + 1 < dp[i]:
                dp[i] = dp[j] + 1
print(dp[n])