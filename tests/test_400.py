def test_400_frames_never_echo_values_paths_or_error_text():
    import asyncio, httpx, json
    from kitani_miner.main import Miner
    cases = [
        ({"error": {"param":"tools","message":"Invalid schema PRIVATE"}}, "invalid_schema", "tools"),
        ({"message":"This model's maximum context length is 30000. PRIVATE"}, "context_length","unknown"),
        ({"message":"Requested top_logprobs exceeds maximum PRIVATE"}, "logprobs_limit","top_logprobs"),
        ({"detail":[{"loc":["body","temperature","PRIVATE"],"msg":"must be between 0 and 2","input":"PRIVATE"}]}, "out_of_range","temperature"),
        ({"error":{"param":"PRIVATE","message":"PRIVATE"}},None,None),
        ({"error":{"param":["tools"],"message":"PRIVATE"}},None,None),
        ({"message":"Unsupported Qwen4 reasoning_effort PRIVATE"}, "unsupported","reasoning_effort"),
        ({"message":"PRIVATE"*3000,"param":"temperature"},None,None),
        ("not json PRIVATE",None,None),
    ]
    frames=[]
    async def send(f):
        frames.append(f)
    async def run():
        m=Miner(None,"wss://x","http://up",{"m":1},tee=False,tier="open")
        for data,reason,param in cases:
            def handler(request):
                return httpx.Response(400,json=data) if isinstance(data,dict) else httpx.Response(400,text=data)
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
                await m.serve(http,send,"s1",{"model":"m","messages":[{"content":"PRIVATE"}]})
            expected={"type":"error","id":"s1","message":"upstream_400"}
            if reason:
                expected.update(reason=reason,parameter=param)
            assert frames[-1]==expected
    asyncio.run(run())
    assert "PRIVATE" not in json.dumps(frames)
