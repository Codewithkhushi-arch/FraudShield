import urllib.request
import csv

print('Downloading ARFF from OpenML and converting to CSV... This might take a few minutes (150MB).')
url = 'https://openml.org/data/v1/download/1673544/creditcard.arff'

req = urllib.request.urlopen(url)
out = open('creditcard.csv', 'w', newline='', encoding='utf-8')
writer = csv.writer(out)

in_data = False
headers = []

for line in req:
    line_str = line.decode('utf-8').strip()
    if not line_str:
        continue
    
    if line_str.lower().startswith('@attribute'):
        headerName = line_str.split()[1]
        # Remove quotes around column names if present
        headerName = headerName.replace("'", "").replace('"', '')
        headers.append(headerName)
    elif line_str.lower().startswith('@data'):
        in_data = True
        writer.writerow(headers)
    elif in_data:
        # ARFF data lines are comma separated. OpenML creditcard format uses target as '0' or '1' (in quotes sometimes)
        row = line_str.split(',')
        row = [x.replace("'", "").replace('"', '') for x in row]
        # In openml dataset, the target column is named 'Class' and its values are '0' and '1'
        writer.writerow(row)

out.close()
print('Download and conversion complete! saved to creditcard.csv')
