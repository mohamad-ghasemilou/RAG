import os
from dotenv import load_dotenv
from langfuse import get_client

load_dotenv()

print("Public key configured:", bool(os.getenv("LANGFUSE_PUBLIC_KEY")))
print("Secret key configured:", bool(os.getenv("LANGFUSE_SECRET_KEY")))
print("Base URL:", os.getenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com"))

langfuse = get_client()

with langfuse.start_as_current_observation(
    as_type="span",
    name="langfuse-connection-test",
    input={"question": "name a captain"},
) as span:
    span.update(output={"answer": "Captain Ahab"})

langfuse.flush()
print("Test trace submitted.")