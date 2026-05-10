from reportlab.pdfgen import canvas

def generate_receipt(name, amount):
    c = canvas.Canvas("receipt.pdf")
    c.drawString(100, 750, "College Payment Receipt")
    c.drawString(100, 720, f"Name: {name}")
    c.drawString(100, 700, f"Amount Paid: ₹{amount}")
    c.save()
