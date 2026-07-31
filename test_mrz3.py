from mrz.checker.td3 import TD3CodeChecker
from mrz.checker.td1 import TD1CodeChecker
from mrz.checker.td2 import TD2CodeChecker

mrz_string = "P<UTODC2153243<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n7408122F1204159UTO<<<<<<<<<<<<<6"
lines = mrz_string.replace(' ', '').split('\n')
# pad to 44
lines = [l.ljust(44, '<') for l in lines]
padded = '\n'.join(lines)
c = TD3CodeChecker(padded)
print(c.fields().document_type)
print(c.fields().birth_date)
