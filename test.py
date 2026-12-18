import asyncio
import httpx2


async def main():
    async with httpx2.AsyncClient(
        proxy="http://127.0.0.1:12000",
        timeout=30,
        trust_env=False
    ) as client:

        response = await client.get("https://mcp.kiwi.com")

        print(response.status_code)


asyncio.run(main())