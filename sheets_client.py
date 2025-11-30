import gspread
from oauth2client.service_account import ServiceAccountCredentials

class SheetsClient:
    def __init__(self, spreadsheet_id, sheet_name,
                 cred_path="service_account.json"):
        scope = [
            "https://spreadsheets.google.com/feeds",
            "https://www.googleapis.com/auth/drive",
        ]
        creds = ServiceAccountCredentials.from_json_keyfile_name(cred_path, scope)
        client = gspread.authorize(creds)
        self.sheet = client.open_by_key(spreadsheet_id).worksheet(sheet_name)

    def append_row(self, values):
        # values เป็น list เช่น [frame, vehicle_id, speed, lane]
        self.sheet.append_row(values)
