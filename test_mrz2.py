import mrz
from mrz.checker.td3 import TD3CodeChecker
mrz_string = "P<UTODC2153243<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n7408122F1204159UTO<<<<<<<<<<<<<6"
print(TD3CodeChecker(mrz_string).fields().document_type)
