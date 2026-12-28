"""FacePort's original, faceted FP mark. All paths are in 256 px design units."""
from io import BytesIO
from pathlib import Path
import struct
from PIL import Image, ImageDraw, ImageOps

HERE=Path(__file__).resolve().parent
OUT=HERE.parent/'faceport.ico'
SIZES=(16,20,24,32,40,48,64,96,128,256)


def draw(small=False):
    up=4
    side=up*256
    size=(side,side)
    canvas=Image.new('RGBA',size)
    ink=ImageDraw.Draw(canvas)
    def poly(col,*pts):
        ink.polygon([(round(up*x),round(up*y)) for x,y in pts],fill=col)
    def tile(edge,lo,hi,r):
        mask=Image.new('L',size)
        ImageDraw.Draw(mask).rounded_rectangle((edge*up,edge*up,side-edge*up-1,side-edge*up-1),r*up,255)
        gradient=Image.linear_gradient('L').resize(size)
        canvas.paste(ImageOps.colorize(gradient,lo,hi),(0,0),mask)
    tile(4,'#457283','#122937',58)
    tile(7,'#162d40','#081322',55)
    a=(128,24); b=(217,72); c=(208,175); d=(128,235); e=(48,175); f=(39,72)
    poly('#67f7d4',a,b,c,d,e,f)
    poly('#95ffe5',f,a,(127,64))
    poly('#60edcf',a,b,(127,64))
    poly('#26bfae',e,d,(128,129))
    poly('#28afae',d,c,(128,129))
    poly('#56dac1',b,c,(128,129))
    poly('#49ddbf',f,e,(128,129))
    if not small:
        poly('#adfff0',f,(127,64),(128,73))
        poly('#7ef2d4',b,(127,64),(128,73))
    # One negative-space contour draws the profile and the letter F.
    if small:
        outline=((79,181),(79,98),(130,70),(175,95),(175,116),
                 (193,140),(175,145),(168,172),(138,177),(138,195),(118,209),(118,159),(151,144),(151,122),(108,143),(108,199))
    else:
        outline=((77,181),(77,96),(128,68),(173,91),(179,112),(176,121),
                 (191,139),(177,143),(176,152),(170,154),(174,159),
                 (169,162),(167,173),(159,177),(138,174),(138,196),
                 (118,210),(118,159),(147,144),(147,121),(106,142),(106,198))
    poly('#0c2132',*outline)
    poly('#64eaca',(106,112),(129,100),(148,109),(106,131))
    return canvas


def build():
    full=draw()
    small=draw(True)
    full.resize((512,512),Image.Resampling.LANCZOS).save(HERE/'preview.png')
    header=struct.pack('<HHH',0,1,len(SIZES))
    offset=6+16*len(SIZES)
    body=bytearray()
    for width in SIZES:
        layer=(small if width<=24 else full).resize((width,width),Image.Resampling.LANCZOS)
        buf=BytesIO()
        if width<96:
            # 32-bit BGRA DIB with binary fallback AND mask.
            buf.write(struct.pack('<IiiHHIIiiII',40,width,width*2,1,32,0,width**2*4,0,0,0,0))
            flip=layer.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            buf.write(flip.tobytes('raw','BGRA'))
            for y in range(width):
                r=0
                for x in range(width):
                    if flip.getpixel((x,y))[3]<32:r|=1<<(width-1-x)
                count=((width+31)//32)*4
                buf.write((r<<(8*count-width)).to_bytes(count,'big'))
        else:
            layer.save(buf,'PNG')
        block=buf.getvalue()
        header+=struct.pack('<BBBBHHII',width%256,width%256,0,0,1,32,len(block),offset+len(body))
        body.extend(block)
    OUT.write_bytes(header+body)
    with Image.open(OUT) as img:
        assert img.ico.sizes()=={(w,w) for w in SIZES}
        for w in SIZES:
            icon=img.ico.getimage((w,w))
            assert icon.mode=='RGBA' and icon.getpixel((0,0))[3]<5 and icon.getpixel((w//2,w//2))[3]>245
    print(OUT.name,*SIZES)


if __name__=='__main__':build()
