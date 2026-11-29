from google.colab import userdata
for n in ['ROBOFLOW_API_KEY']:
    try:
        v = userdata.get(n)
        print(n, 'ok len', len(v or ''))
    except Exception as e:
        print(n, type(e).__name__, str(e)[:120])
