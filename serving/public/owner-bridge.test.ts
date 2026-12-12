import {expect, test} from "bun:test";
import {weatherReply} from "./owner-bridge.mjs";

const id = crypto.randomUUID();
function jsonReply(text: string) {
  return new Response(text, {headers: {"Content-Type":"application/json", "Content-Length": String(text.length)}});
}

test("an observation goes to the local writer with the original id and tap time", async () => {
  const input = {id, condition: "light", observed_at: 300, location: {place:"home"}};
  const reply = await weatherReply({id, action:"recordObservation", input}, async (url, options) => {
    expect(String(url)).toBe("http://127.0.0.1:8767/api/observations");
    expect(options.method).toBe("POST");
    expect(options.redirect).toBe("error");
    expect(JSON.parse(options.body)).toEqual(input);
    return jsonReply(JSON.stringify({receipt:{id}}));
  });
  expect(JSON.parse(reply.body).receipt.id).toBe(id);
});

test("the device only serves named operations and bounded replay dates", async () => {
  await expect(weatherReply({id, action:"unknown", input:null})).rejects.toThrow("Invalid weather operation");
  const reply = await weatherReply({id, action:"stormReplay", input:{start:"invalid",end:"2026-12-05"}});
  expect(reply.status).toBe(400);
  await weatherReply({id, action:"stormReplay", input:{start:"2026-12-01",end:"2026-12-05"}}, async (url, options) => {
    expect(url.href).toBe("http://127.0.0.1:8767/api/history?start=2026-12-01&end=2026-12-05");
    expect(options.method).toBe("GET");
    return jsonReply("{}");
  });
});
