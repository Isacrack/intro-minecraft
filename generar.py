from PIL import Image, ImageDraw, ImageFont
import math, random, zipfile, json, io
random.seed(14)
W,H=640,360
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',38)
small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
metadata={'id':'aventura_de_bloques','name':'Aventura de bloques','author':'Arena','version':'1.0.0','description':'Una breve intro pixelada inspirada en mundos de bloques.','fps':15}
with zipfile.ZipFile('aventura-de-bloques.zip','w',zipfile.ZIP_DEFLATED) as z:
 z.writestr('intro_pack.json',json.dumps(metadata,ensure_ascii=False,indent=2))
 for i in range(75):
  im=Image.new('RGB',(W,H)); d=ImageDraw.Draw(im)
  for y in range(H):
   t=y/H; d.line((0,y,W,y),fill=(int(24+87*t),int(57+100*t),int(100+94*t)))
  d.ellipse((460,45,520,105),fill='#f5d985')
  d.polygon([(0,224),(85,145),(141,199),(226,125),(325,219),(404,158),(480,215),(550,160),(640,220),(640,360),(0,360)],fill='#445c61')
  d.polygon([(0,247),(100,205),(190,251),(290,199),(388,245),(510,204),(640,248),(640,360),(0,360)],fill='#345749')
  d.rectangle((0,267,640,360),fill='#5b432e'); d.rectangle((0,258,640,277),fill='#62874c')
  for x in range(0,640,32):
   d.rectangle((x,278+(x%64)//8,x+27,284+(x%64)//8),fill='#72553a')
  for x in (42,150,494,575):
   h=30+(x%3)*8; d.rectangle((x,230-h,x+13,258),fill='#5f402b'); d.rectangle((x-22,196-h,x+34,236-h),fill='#345f39'); d.rectangle((x-10,184-h,x+22,206-h),fill='#437746')
  fade=min(1,i/15,(74-i)/12); fade=max(0,fade)
  text='AVENTURA DE BLOQUES'; box=d.textbbox((0,0),text,font=font); tw=box[2]-box[0]; x=(W-tw)//2; y=115
  overlay=Image.new('RGBA',(W,H)); od=ImageDraw.Draw(overlay); a=int(255*fade)
  od.text((x+3,y+4),text,font=font,fill=(0,0,0,int(a*.7)),stroke_width=2,stroke_fill=(0,0,0,int(a*.7)))
  od.text((x,y),text,font=font,fill=(245,240,214,a),stroke_width=2,stroke_fill=(51,47,35,a))
  sub='UN MUNDO POR DESCUBRIR'; sb=od.textbbox((0,0),sub,font=small); od.text(((W-(sb[2]-sb[0]))//2,170),sub,font=small,fill=(255,255,255,a))
  im=Image.alpha_composite(im.convert('RGBA'),overlay).convert('RGB')
  b=io.BytesIO(); im.save(b,'JPEG',quality=85); z.writestr(f'intro/frame_{i+1:04}.jpg',b.getvalue())
  if i==37:
   b=io.BytesIO(); im.save(b,'PNG'); z.writestr('thumbnail.png',b.getvalue())
print('Pack creado')
