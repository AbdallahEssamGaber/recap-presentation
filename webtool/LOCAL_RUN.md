# Local Run

1. Set environment variables:

## Windows PowerShell

$env:GEMINI_API_KEY="your_gemini_key"
$env:GAMMA_API_KEY="your_gamma_key"
$env:PIPELINE_WORKERS="4"
$env:GEMINI_CONCURRENCY="2"
$env:GAMMA_CONCURRENCY="1"

Recommended starter profile for speed + stability:

- `4/2/1` means total workers/Gemini/Gamma and is usually fast while avoiding Gamma bottlenecks.

2. Install dependencies:

python -m pip install -r requirements.txt

3. Start server:

uvicorn webtool.main:app --reload --host 127.0.0.1 --port 8000

4. Open browser:

http://127.0.0.1:8000
