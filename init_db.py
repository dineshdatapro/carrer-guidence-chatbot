from database import init_db, save_user

def create_default_admin():
    """Create a default admin user"""
    admin_username = 'admin'
    admin_password = 'admin123'
    admin_email = 'admin@example.com'
    
    if save_user(admin_username, admin_password, admin_email):
        print("Default admin user created successfully!")
        print(f"Username: {admin_username}")
        print(f"Password: {admin_password}")
        print(f"Email: {admin_email}")
    else:
        print("Admin user already exists or there was an error creating the admin user.")

if __name__ == '__main__':
    # Initialize database
    init_db()
    # Create default admin user
    create_default_admin() 