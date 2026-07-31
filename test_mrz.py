from mrz.checker.td3 import TD3CodeChecker
mrz_string = "P<UTODC2153243<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n7408122F1204159UTO<<<<<<<<<<<6"
try:
    c = TD3CodeChecker(mrz_string)
    fields = c.fields()
    print("FIELDS:", dir(fields))
    print("doc_type:", fields.document_type)
except Exception as e:
    print("Error:", e)
