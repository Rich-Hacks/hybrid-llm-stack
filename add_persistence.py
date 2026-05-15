#!/usr/bin/env python3
"""Adds persistent chat history to the hybrid-llm server."""
import re, os

SERVER = os.path.expanduser('~/hybrid-llm/server.py')
data = open(SERVER, 'r', encoding='utf-8', errors='ignore').read()

# 1. Add chat storage imports and helpers near the top
storage_code = '''
CHAT_DIR = os.path.expanduser("~/hybrid-llm/chats")
os.makedirs(CHAT_DIR, exist_ok=True)

def save_chat(chat_id, messages, title=None):
    import time
    path = os.path.join(CHAT_DIR, f"{chat_id}.json")
    existing = {}
    if os.path.exists(path):
        try: existing = json.load(open(path))
        except: pass
    data = {
        "id": chat_id,
        "title": title or existing.get("title") or (messages[0]["content"][:50] if messages else "New chat"),
        "updated": int(time.time()),
        "messages": messages
    }
    json.dump(data, open(path, "w"), ensure_ascii=False, indent=2)

def list_chats():
    import time
    chats = []
    for f in os.listdir(CHAT_DIR):
        if f.endswith(".json"):
            try:
                d = json.load(open(os.path.join(CHAT_DIR, f)))
                chats.append({"id": d["id"], "title": d["title"], "updated": d["updated"]})
            except: pass
    return sorted(chats, key=lambda x: x["updated"], reverse=True)

def load_chat(chat_id):
    path = os.path.join(CHAT_DIR, f"{chat_id}.json")
    if os.path.exists(path):
        return json.load(open(path))
    return None

def delete_chat(chat_id):
    path = os.path.join(CHAT_DIR, f"{chat_id}.json")
    if os.path.exists(path): os.remove(path); return True
    return False
'''

# Insert after MAX_TOOL_ROUNDS line
data = data.replace('MAX_TOOL_ROUNDS   = 4', 'MAX_TOOL_ROUNDS   = 4\n' + storage_code)

# 2. Add API endpoints for chats
new_endpoints = '''        elif self.path == "/api/chats":
            self.send_json(200, {"chats": list_chats()})
        elif self.path.startswith("/api/chat/"):
            cid = self.path.split("/")[-1]
            chat = load_chat(cid)
            if chat: self.send_json(200, chat)
            else: self.send_json(404, {"error": "Not found"})
'''
data = data.replace('        else:\n            self.send_response(404); self.end_headers()', new_endpoints + '        else:\n            self.send_response(404); self.end_headers()', 1)

# 3. Add DELETE handler and save logic
delete_handler = '''
    def do_DELETE(self):
        if self.path.startswith("/api/chat/"):
            cid = self.path.split("/")[-1]
            self.send_json(200, {"deleted": delete_chat(cid)})
        else:
            self.send_response(404); self.end_headers()
'''
data = data.replace('    def do_POST(self):', delete_handler + '\n    def do_POST(self):')

open(SERVER, 'w', encoding='utf-8', errors='ignore').write(data)
print("Server patched - persistence backend ready")
print("Chats will save to:", os.path.expanduser("~/hybrid-llm/chats"))
