"""Point X-RAY at a throw-away data directory BEFORE any xray module is imported: tests never touch real projects."""
import os
import tempfile

os.environ["XRAY_DATA"] = tempfile.mkdtemp(prefix="xray-test-")
