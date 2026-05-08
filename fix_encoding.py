import sys
sys.stdout.reconfigure(encoding='utf-8')

files = ['preprocess.py', 'eda.py', 'train_models.py', 'predict.py']
fix = 'import sys\nsys.stdout.reconfigure(encoding="utf-8")\n\n'

for f in files:
    with open(f, 'r', encoding='utf-8') as fh:
        content = fh.read()
    if 'sys.stdout.reconfigure' not in content:
        first = content.find('"""')
        second = content.find('"""', first + 3) + 3
        content = content[:second] + '\n' + fix + content[second:]
        with open(f, 'w', encoding='utf-8') as fh:
            fh.write(content)
        print('Fixed:', f)
    else:
        print('Already fixed:', f)
