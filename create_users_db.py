import pandas as pd

# Create a new DataFrame with default admin user
users_df = pd.DataFrame({
    'username': ['admin'],
    'password': ['admin123'],
    'email': ['admin@example.com']
})

# Save to Excel file
users_df.to_excel('users.xlsx', index=False, engine='openpyxl')

print("Users database created successfully!") 