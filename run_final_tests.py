import subprocess
result = subprocess.run(
    [r'.venv\Scripts\python.exe', '-m', 'pytest', 'tests/', '-v'],
    capture_output=True, text=True, timeout=60
)
lines = result.stdout.split('\n')
passed = []
failed = []
for line in lines:
    if 'PASSED' in line and 'test_' in line:
        passed.append(line)
    if 'FAILED' in line and 'test_' in line:
        failed.append(line)
print(f"PASSED: {len(passed)}")
for p in passed:
    print("  " + p)
if len(passed) > 5:
    print(f"  ... and {len(passed) - 5} more")
print(f"\nFAILED: {len(failed)}")
for f in failed:
    print("  " + f)
print(f"\nReturn code: {result.returncode}")