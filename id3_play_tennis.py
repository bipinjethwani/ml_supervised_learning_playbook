"""
ID3 Decision Tree for PlayTennis Dataset
=========================================
Run ID3 and output the tree structure for hand comparison.
"""

from chefboost import Chefboost as chef
import pandas as pd

# PlayTennis Dataset
data = {
    'Outlook':  ['Sunny', 'Sunny', 'Overcast', 'Rain', 'Rain', 'Rain', 
                 'Overcast', 'Sunny', 'Sunny', 'Rain', 'Sunny', 'Overcast',
                 'Overcast', 'Rain'],
    'Temp':     ['Hot', 'Hot', 'Hot', 'Mild', 'Cool', 'Cool', 
                 'Cool', 'Mild', 'Cool', 'Mild', 'Mild', 'Mild',
                 'Hot', 'Mild'],
    'Humidity': ['High', 'High', 'High', 'High', 'Normal', 'Normal', 
                 'Normal', 'High', 'Normal', 'Normal', 'Normal', 'High',
                 'Normal', 'High'],
    'Wind':     ['Weak', 'Strong', 'Weak', 'Weak', 'Weak', 'Strong', 
                 'Strong', 'Weak', 'Weak', 'Weak', 'Strong', 'Strong',
                 'Weak', 'Strong'],
    'Decision': ['No', 'No', 'Yes', 'Yes', 'Yes', 'No', 
                 'Yes', 'No', 'Yes', 'Yes', 'Yes', 'Yes',
                 'Yes', 'No']
}

df = pd.DataFrame(data)
print("=" * 60)
print("PlayTennis Dataset")
print("=" * 60)
print(df.to_string(index=False))
print()

# Train with ID3
print("\n🌳 Building ID3 Decision Tree (Entropy/Information Gain)")
print("=" * 60)
config = {'algorithm': 'ID3'}
model = chef.fit(df.copy(), config=config)

# Read and display the generated tree rules
print("\n" + "=" * 60)
print("DECISION TREE STRUCTURE (from rules.py)")
print("=" * 60)

with open('outputs/rules/rules.py', 'r') as f:
    rules_code = f.read()
    print(rules_code)

# Parse and display in a more tree-like format
print("\n" + "=" * 60)
print("TREE VISUALIZATION (for hand comparison)")
print("=" * 60)

def visualize_tree_from_rules():
    """Parse rules.py and create a visual tree representation"""
    with open('outputs/rules/rules.py', 'r') as f:
        lines = f.readlines()
    
    tree_lines = []
    indent_map = {0: ""}
    
    for line in lines[1:]:  # Skip function definition
        if line.strip().startswith('#') or not line.strip():
            continue
        if 'return' in line or 'if ' in line or 'elif ' in line or 'else' in line:
            # Count indentation
            stripped = line.lstrip()
            indent = len(line) - len(stripped)
            indent_level = indent // 3
            
            if 'if ' in line or 'elif ' in line:
                # Extract condition
                if 'obj[0]' in line:
                    feature = 'Outlook'
                elif 'obj[1]' in line:
                    feature = 'Temp'
                elif 'obj[2]' in line:
                    feature = 'Humidity'
                elif 'obj[3]' in line:
                    feature = 'Wind'
                else:
                    feature = '?'
                
                # Extract value
                import re
                match = re.search(r"== '(\w+)'", line)
                if match:
                    value = match.group(1)
                    prefix = "│   " * (indent_level - 1) + "├── " if indent_level > 0 else ""
                    tree_lines.append(f"{prefix}[{feature} = {value}]")
            
            elif 'return' in line:
                import re
                match = re.search(r"return '?(\w+)'?", line)
                if match:
                    result = match.group(1)
                    prefix = "│   " * indent_level + "└── "
                    tree_lines.append(f"{prefix}→ {result}")
            
            elif 'else' in line:
                pass  # Will be handled by return
    
    return "\n".join(tree_lines)

print(visualize_tree_from_rules())

# Also print a clean summary
print("\n" + "=" * 60)
print("TREE SUMMARY")
print("=" * 60)
print("""
Based on ID3 algorithm using Information Gain (Entropy):

Root split is on: OUTLOOK (highest information gain)

                      [Outlook]
                    /    |     \\
               Sunny  Overcast  Rain
                 |       |        |
                ...     Yes      ...

Check the rules.py output above for the complete tree!
""")

# Test all instances to verify
print("\n" + "=" * 60)
print("VERIFICATION: Predictions on Training Data")
print("=" * 60)
for i in range(len(df)):
    instance = df.iloc[i].drop('Decision')
    actual = df.iloc[i]['Decision']
    predicted = chef.predict(model, instance)
    status = "✓" if actual == predicted else "✗"
    print(f"Day {i+1}: {status} Actual={actual}, Predicted={predicted}")
